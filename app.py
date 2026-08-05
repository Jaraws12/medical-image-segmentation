import streamlit as st
import torch
import tempfile

from src.model import get_model
from src.inference import segment_image
from src.chatbot import ask_ai
from src.prompts import medical_prompt
import cv2
from src.report import generate_report


# ---------------------------------------
# Streamlit Page Config
# ---------------------------------------
st.set_page_config(
    page_title="Medical AI Assistant",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------
# Load Segmentation Model
# ---------------------------------------
@st.cache_resource
def load_segmentation_model():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model()

    model.load_state_dict(
        torch.load(
            "models/best_model.pth",
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    return model, device


model, device = load_segmentation_model()



# ---------------------------------------
# Sidebar
# ---------------------------------------
with st.sidebar:

    st.title("🩺 Medical AI")

    st.markdown("---")

    st.subheader("Model Information")

    st.write("**Architecture:** U-Net")

    st.write("**Encoder:** ResNet34")

    st.write(f"**Device:** {device}")

    st.write("**Task:** Lung Segmentation")

    st.markdown("---")

    st.subheader("Instructions")

    st.write("""
1. Upload a chest X-ray.
2. Wait for segmentation.
3. View the predicted mask.
4. Ask questions in the chat.
""")

    st.markdown("---")

    st.info(
        "⚠ This application is for educational purposes only and is not a diagnostic tool."
    )

# ---------------------------------------
# Title
# ---------------------------------------
st.title("🩺 Medical AI Assistant")

st.write(
    "Upload a chest X-ray, view the lung segmentation, and ask questions about it."
)

# ---------------------------------------
# Upload Image
# ---------------------------------------
uploaded_file = st.file_uploader(
    "Upload Chest X-ray",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Save uploaded image temporarily
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    temp_file.write(uploaded_file.read())
    image_path = temp_file.name

    # Run Segmentation
    (
        original,
        prediction,
        overlay,
        inference_time,
        lung_percentage
    ) = segment_image(
        model,
        device,
        image_path
    )

    # Store in session state
    st.session_state["prediction"] = prediction
    st.session_state["original"] = original
    st.session_state["overlay"] = overlay
    st.session_state["image_path"] = image_path
    st.session_state["lung_percentage"] = lung_percentage
    st.session_state["inference_time"] = inference_time
    st.session_state["messages"] = []
    st.success("✅ Lung segmentation completed successfully!")

    # ---------------------------------------
    # AI Analysis Panel
    # ---------------------------------------
    st.subheader("🩺 AI Analysis")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            label="Model",
            value="U-Net + ResNet34"
        )

    with c2:
        st.metric(
            label="Device",
            value=str(device).upper()
        )

    with c3:
        st.metric(
            label="Inference Time",
            value=f"{inference_time:.3f} sec"
        )

    c4, c5 = st.columns(2)

    with c4:
        st.metric(
            label="Segmented Lung Area",
            value=f"{lung_percentage:.2f}%"
        )

    with c5:
        st.metric(
            label="Image Size",
            value=f"{original.shape[1]} × {original.shape[0]}"
        )

    st.divider()

    # ---------------------------------------
    # Display Images
    # ---------------------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(
            original,
            caption="Original X-ray",
            use_container_width=True
        )

    with col2:
        st.image(
            prediction,
            caption="Predicted Lung Mask",
            use_container_width=True,
            clamp=True
        )

    with col3:
        st.image(
            overlay,
            caption="Overlay",
            use_container_width=True
        )
        
        
    cv2.imwrite("temp_original.png", original)

    cv2.imwrite(
    "temp_mask.png",
    (prediction*255).astype("uint8")
)

    cv2.imwrite(
    "temp_overlay.png",
    cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )
)    
        
        
    

    mask_bytes = cv2.imencode(
    ".png",
    (prediction * 255).astype("uint8")
    )[1].tobytes()

    st.download_button(
    label="⬇ Download Lung Mask",
    data=mask_bytes,
    file_name="lung_mask.png",
    mime="image/png"
) 


    overlay_bytes = cv2.imencode(
    ".png",
    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
)[1].tobytes()

    st.download_button(
    label="⬇ Download Overlay",
    data=overlay_bytes,
    file_name="overlay.png",
    mime="image/png"
)
    
    if st.button("📄 Generate PDF Report"):

        report_path = generate_report(
        original_path="temp_original.png",
        mask_path="temp_mask.png",
        overlay_path="temp_overlay.png",
        lung_percentage=lung_percentage,
        inference_time=inference_time,
        ai_response="Lung segmentation completed successfully."
    )

        with open(report_path, "rb") as f:

            st.download_button(
            "⬇ Download Report",
            f,
            file_name="Medical_Report.pdf",
            mime="application/pdf"
        )   

# ---------------------------------------
# Chat History
# ---------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------
# Chat Input
# ---------------------------------------
user_question = st.chat_input(
    "Ask something about the uploaded X-ray..."
)
if user_question and "image_path" not in st.session_state:
    st.warning("⚠ Please upload a chest X-ray before asking image-related questions.")
    st.stop()

if user_question:

    # Show user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    # Build Prompt
    if "prediction" in st.session_state:

        ai_prompt = medical_prompt(
    user_question,
    lung_percentage=st.session_state["lung_percentage"],
    inference_time=st.session_state["inference_time"]
)

    else:

        ai_prompt = f"""
You are an AI Medical Imaging Assistant.

The user has not uploaded any image yet.

Answer the following question:

{user_question}
"""

    # Generate AI Response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            if "image_path" in st.session_state:

                response = ask_ai(
                    ai_prompt,
                    st.session_state["image_path"]
                )

            else:

                response = ask_ai(ai_prompt)

            st.markdown(response)

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )