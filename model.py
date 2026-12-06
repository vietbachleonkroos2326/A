import math
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
FACE_CROP_MARGIN = 1.45
fill_rgb = (124, 116, 104)

@lru_cache(maxsize=1)
def face_detector():
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    if detector.empty():
        raise RuntimeError('OpenCV không tìm thấy Haar cascade phát hiện mặt.')
    return detector

def prepare_face(image):
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    min_face = max(24, round(min(image.size) * 0.08))
    faces = face_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                            minSize=(min_face, min_face))
    if len(faces) == 0:
        return None

    # Ưu tiên mặt lớn. Với các khung gần cùng kích thước, ưu tiên mặt gần tâm ảnh.
    x, y, w, h = max(faces, key=lambda b: (
        int(b[2]) * int(b[3]) / (
            1 + math.hypot((b[0] + b[2] / 2) / image.width - 0.5,
                           (b[1] + b[3] / 2) / image.height - 0.5)
        )
    ))
    side = max(1, round(max(w, h) * FACE_CROP_MARGIN))
    left = round(x + w / 2 - side / 2)
    top = round(y + h / 2 - side / 2)
    box = (max(0, left), max(0, top), min(image.width, left + side),
           min(image.height, top + side))
    crop = image.crop(box)
    canvas = Image.new('RGB', (side, side), fill_rgb)
    canvas.paste(crop, (box[0] - left, box[1] - top))
    return canvas.resize((256, 256), Image.Resampling.BICUBIC)

class GEGLU(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.projection = nn.Linear(input_dim, 2 * output_dim)

    def forward(self, features):
        values, gate = self.projection(features).chunk(2, dim=-1)
        return values * nn.functional.gelu(gate)


class WebcamClassifier:
    def __init__(self, checkpoint_dir, base_weights, tta=False, single_fold=False):
        paths = [checkpoint_dir / f'kfold_fold_{i:02d}_best.pt'
                 for i in range(1, 2 if single_fold else 6)]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError('Thiếu checkpoint:\n' + '\n'.join(missing))

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Đang nạp {len(paths)} checkpoint trên {self.device}', flush=True)
        self.tta = tta
        self.transform = WEIGHTS.transforms()
        first = torch.load(paths[0], map_location='cpu', weights_only=True)
        self.classes = list(first['classes'])
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError('Checkpoint có danh sách nhãn không hợp lệ.')

        self.model = vit_b_16(weights=WEIGHTS if base_weights is None else None)
        if base_weights is not None:
            weights = torch.load(base_weights, map_location='cpu', weights_only=True)
            self.model.load_state_dict(weights)

        # Head GEGLU của notebook. Suy ra chiều ẩn từ tensor đã lưu.
        head_weight = first['state_dict'].get('heads.1.projection.weight')
        if head_weight is None:
            raise ValueError('Checkpoint cần được huấn luyện bằng bản notebook có head GEGLU.')
        hidden_dim = head_weight.shape[0] // 2
        self.model.heads = nn.Sequential(
            nn.Dropout(0.10),
            GEGLU(self.model.hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, len(self.classes)),
        )
        self.model.to(self.device).eval()
        self.parameters = dict(self.model.named_parameters())

        block_prefix = 'encoder.layers.encoder_layer_'
        block_ids = {
            name[len(block_prefix):].split('.')[0]
            for name in first['state_dict'] if name.startswith(block_prefix)
        }
        expected = {
            name for name in self.parameters
            if name.startswith(('heads.', 'encoder.ln.'))
            or (name.startswith(block_prefix)
                and name[len(block_prefix):].split('.')[0] in block_ids)
        }
        if not block_ids:
            raise ValueError('Checkpoint thiếu ViT encoder blocks đã fine-tune.')

        self.states = []
        for path in paths:
            saved = first if path == paths[0] else torch.load(path, map_location='cpu', weights_only=True)
            state = saved['state_dict']
            if list(saved['classes']) != self.classes or set(state) != expected:
                raise ValueError(f'Checkpoint không khớp cấu hình hoặc thứ tự nhãn: {path}')
            for name, value in state.items():
                if value.shape != self.parameters[name].shape:
                    raise ValueError(f'Sai kích thước tensor {name} trong {path}')
            self.states.append({name: tensor.to(self.device) for name, tensor in state.items()})
        self.active_fold = None
        face_detector()

    @torch.inference_mode()
    def predict(self, frame):
        with Image.open(BytesIO(frame)) as source:
            if source.width * source.height > 4_000_000:
                raise ValueError('Khung hình quá lớn.')
            image = ImageOps.exif_transpose(source).convert('RGB')
        crop = prepare_face(image)
        if crop is None:
            return {'detected': False, 'scores': []}

        views = [crop]
        if self.tta:
            views += [TF.hflip(crop)]
            views += [TF.rotate(crop, degrees, interpolation=InterpolationMode.BILINEAR,
                                fill=fill_rgb) for degrees in (-6, 6)]
        batch = torch.stack([self.transform(view) for view in views]).to(self.device)
        outputs = []
        for fold, state in enumerate(self.states):
            if self.active_fold != fold:
                for name, tensor in state.items():
                    self.parameters[name].copy_(tensor)
                self.active_fold = fold
            outputs.append(self.model(batch).float().softmax(dim=-1).mean(dim=0))
        scores = torch.stack(outputs).mean(dim=0).cpu().tolist()
        ranking = sorted(zip(self.classes, scores), key=lambda pair: pair[1], reverse=True)
        return {'detected': True, 'scores': [
            {'label': label, 'score': score} for label, score in ranking
        ]}
