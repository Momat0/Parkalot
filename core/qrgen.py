import qrcode
from io import BytesIO
import base64

def calculate_crc16_iso_iec_13239(data):
    """CRC16-ISO/IEC 13239 for EMVCo QR Codes"""
    crc = 0xFFFF
    poly = 0x1021

    for byte in data.encode('ascii'):
        crc ^= (byte << 8)
        for _ in range(8):
            if (crc & 0x8000):
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF

    return format(crc, '04X').upper()

def create_tlv(tag, value):
    """Create TLV triplet"""
    value = str(value)
    length = f"{len(value):02d}"
    return f"{tag}{length}{value}"

def generate_emvco_qr(amount_npr, merchant_id, merchant_name, city, purchase_order_id=None):
    """Generate EMVCo QR with correct CRC"""
    payload = ""
    payload += create_tlv("00", "01")
    payload += create_tlv("01", "12")

    merchant_sub = create_tlv("00", merchant_id)
    payload += create_tlv("29", merchant_sub)

    payload += create_tlv("52", "5812")
    payload += create_tlv("58", "NP")
    payload += create_tlv("59", merchant_name.ljust(25))
    payload += create_tlv("60", city.ljust(25))
    payload += create_tlv("53", "524")
    payload += create_tlv("54", f"{amount_npr:.2f}")

    if purchase_order_id:
        tag62_value = create_tlv("01", purchase_order_id)
        payload += create_tlv("62", tag62_value)

    # CRC BEFORE Tag 63
    crc = calculate_crc16_iso_iec_13239(payload)
    payload += "6304" + crc

    return payload

def generate_qr_image(qr_string, filename="payment_qr.png"):
    """Generate QR image"""
    qr = qrcode.QRCode(box_size=10, border=4)
    qr.add_data(qr_string)
    qr.make(fit=True)

    img = qr.make_image(fill_color="black", back_color="white")
    img.save(filename)

    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

if __name__ == "__main__":
    qr = generate_emvco_qr(
        amount_npr=69.69,
        merchant_id="TESTID12345",
        merchant_name="Amogus Shop",
        city="Kathmandu",
        purchase_order_id="ORDER_12345"
    )

    # Verify
    tag63_pos = qr.rfind("6304")
    crc_input = qr[:tag63_pos]
    provided_crc = qr[tag63_pos+4:tag63_pos+8]
    calculated_crc = calculate_crc16_iso_iec_13239(crc_input)

    print(f"QR: {qr}")
    print(f"CRC Valid: {provided_crc == calculated_crc} ({provided_crc})")

    # Save image
    generate_qr_image(qr, "test_qr.png")
    print("Saved to test_qr.png")
