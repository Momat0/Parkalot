from core.ocr_pipeline.devanagari.infmodule import ocr as devanagari_ocr
from core.ocr_pipeline.embossed.infmodule import recognize as embossed_ocr
from core.ocr_pipeline.classify import predict_plate

def ocr(img):
    cls = predict_plate(img)
    if cls == '0':
        output=devanagari_ocr(img)
    elif cls == '1':
        output=embossed_ocr(img)
    else:
        return None

    return output