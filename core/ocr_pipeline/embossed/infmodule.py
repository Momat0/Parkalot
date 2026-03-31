import torch
import cv2
import numpy as np
from core.ocr_pipeline.embossed.model import Model  # your model file
from core.ocr_pipeline.embossed.utils import AttnLabelConverter  # from deep-text-recognition-benchmark
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True
saved_model = "models/ocr/dtrb.pth"
character = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Build model
converter = AttnLabelConverter(character)
num_class = len(converter.character)  # 39

model = Model(num_class, input_channel=1, output_channel=512, hidden_size=256)

# Load weights — REMOVE 'module.' PREFIX
state_dict = torch.load(saved_model, map_location='cpu')
new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict, strict=True)  # strict=True to catch errors
model = torch.nn.DataParallel(model).to(device)
model.eval()

def recognize(img):
    # Preprocess EXACTLY like demo.py (use same resize)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (100, 50), interpolation=cv2.INTER_CUBIC)
    img = np.array(img, dtype=np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, 32, 100]

    # Inference
    with torch.no_grad():
        text_for_pred = torch.LongTensor(1, 16).fill_(0).to(device)  # 15 + 1
        preds = model(img, text_for_pred, is_train=False)
        _, pred_index = preds.max(2)
        length = torch.IntTensor([preds.size(1)]).to(device)
        pred = converter.decode(pred_index, length)[0]
        if '[s]' in pred:
            pred = pred[:pred.find('[s]')]
        return pred
