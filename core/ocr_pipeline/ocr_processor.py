from core.ocr_pipeline.devanagari.infmodule import recognize_plate as devanagari_ocr
from core.ocr_pipeline.embossed.infmodule import recognize as embossed_ocr
from core.ocr_pipeline.classify import predict_from_cv2_image as class_plate

def ocr(img):
    cls = class_plate(img)
    if cls == 0:
        output=devanagari_ocr(img)
    elif cls == 1:
        output=embossed_ocr(img)
    else:
        return None

    return output