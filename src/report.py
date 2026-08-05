from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import getSampleStyleSheet

from datetime import datetime


def generate_report(
    original_path,
    mask_path,
    overlay_path,
    lung_percentage,
    inference_time,
    ai_response,
    output_path="report.pdf"
):

    doc = SimpleDocTemplate(output_path)

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "<b>Medical AI Assistant Report</b>",
            styles["Title"]
        )
    )

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
            f"Generated: {datetime.now()}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
            "<b>Model:</b> U-Net (ResNet34)",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"<b>Lung Area:</b> {lung_percentage:.2f} %",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"<b>Inference Time:</b> {inference_time:.3f} sec",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph("<b>Original X-ray</b>", styles["Heading2"])
    )

    elements.append(Image(original_path, width=220, height=220))

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph("<b>Predicted Mask</b>", styles["Heading2"])
    )

    elements.append(Image(mask_path, width=220, height=220))

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph("<b>Overlay</b>", styles["Heading2"])
    )

    elements.append(Image(overlay_path, width=220, height=220))

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph("<b>AI Explanation</b>", styles["Heading2"])
    )

    elements.append(
        Paragraph(ai_response, styles["BodyText"])
    )

    doc.build(elements)

    return output_path