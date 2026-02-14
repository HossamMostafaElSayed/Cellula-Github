"""
Streamlit app for Teeth Classification
Allows users to upload images and get predictions from the trained model
"""

import os
import torch
import streamlit as st
import numpy as np
from PIL import Image
from torchvision import transforms
from config import Config
from src.model import create_model


# Class mapping
CLASS_NAMES = ["CaS", "CoS", "Gum", "MC", "OC", "OLP", "OT"]
CLASS_DESCRIPTIONS = {
    "CaS": "Candidiasis of the soft tissues",
    "CoS": "Coated surfaces",
    "Gum": "Gingival enlargement",
    "MC": "Mouth cancer",
    "OC": "Oral candidiasis",
    "OLP": "Oral lichen planus",
    "OT": "Other"
}


@st.cache_resource
def load_model(config: Config):
    """Load the trained model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        model_arch=config.MODEL_ARCH,
        num_classes=config.NUM_CLASSES,
        freeze_backbone=False
    )
    
    # Load pretrained weights if available
    if os.path.exists("model.pth"):
        model.load_state_dict(torch.load("model.pth", map_location=device))
        st.success("✓ Model loaded successfully!")
    else:
        st.warning("⚠ No trained model found. Using randomly initialized weights.")
    
    model.to(device)
    model.eval()
    return model, device


def preprocess_image(image: Image.Image, image_size: tuple) -> torch.Tensor:
    """Preprocess image for model input."""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    return transform(image).unsqueeze(0)


def predict(model, image_tensor: torch.Tensor, device: torch.device) -> tuple:
    """Make prediction on image."""
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
    
    return predicted_class.item(), confidence.item(), probabilities[0].cpu().numpy()


def main():
    st.set_page_config(
        page_title="Teeth Classification",
        page_icon="🦷",
        layout="wide"
    )
    
    # Sidebar
    st.sidebar.title("🦷 Teeth Classification")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio("Select Page", ["Home", "Predict", "About"])
    
    config = Config()
    
    if page == "Home":
        st.title("🦷 Oral Health Classification System")
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.header("Welcome!")
            st.write("""
            This application uses AI to classify oral health conditions from images.
            
            ### Supported Conditions:
            """)
            for class_name, description in CLASS_DESCRIPTIONS.items():
                st.write(f"- **{class_name}**: {description}")
        
        with col2:
            st.header("How to Use")
            st.write("""
            1. Go to the **Predict** page
            2. Upload an oral image
            3. Get instant AI predictions
            4. View confidence scores
            
            ### Features:
            - Real-time predictions
            - Confidence scoring
            - Multiple condition types
            - Fast processing
            """)
    
    elif page == "Predict":
        st.title("🔍 Make Prediction")
        st.markdown("---")
        
        # Load model
        model, device = load_model(config)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Upload Image")
            uploaded_file = st.file_uploader(
                "Choose an oral image",
                type=["jpg", "jpeg", "png", "bmp"],
                help="Upload a clear image of the oral condition"
            )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            
            with col1:
                st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Make prediction
            image_tensor = preprocess_image(image, config.IMAGE_SIZE)
            predicted_class, confidence, probabilities = predict(model, image_tensor, device)
            predicted_name = CLASS_NAMES[predicted_class]
            
            with col2:
                st.subheader("Prediction Results")
                
                # Display main prediction
                st.metric(
                    "Predicted Condition",
                    f"{predicted_name}",
                    f"Confidence: {confidence*100:.1f}%"
                )
                
                st.write(f"**Description**: {CLASS_DESCRIPTIONS[predicted_name]}")
                
                # Display all probabilities
                st.subheader("Confidence Scores")
                
                # Create a dataframe for better visualization
                import pandas as pd
                prob_df = pd.DataFrame({
                    'Condition': CLASS_NAMES,
                    'Confidence (%)': [f"{p*100:.2f}" for p in probabilities]
                }).sort_values('Confidence (%)', key=lambda x: x.str.rstrip('%').astype(float), ascending=False)
                
                st.dataframe(prob_df, use_container_width=True)
                
                # Bar chart
                st.bar_chart(
                    data=dict(zip(CLASS_NAMES, probabilities)),
                    height=300
                )
                
                # Disclaimer
                st.warning("""
                ⚠️ **Disclaimer**: This is an AI model prediction and should not be used as a substitute 
                for professional medical diagnosis. Always consult with a healthcare professional.
                """)
    
    elif page == "About":
        st.title("ℹ️ About")
        st.markdown("---")
        
        st.subheader("Model Information")
        st.write(f"""
        - **Architecture**: {config.MODEL_ARCH.title()}
        - **Input Size**: {config.IMAGE_SIZE}
        - **Number of Classes**: {config.NUM_CLASSES}
        - **Batch Size**: {config.BATCH_SIZE}
        """)
        
        st.subheader("Project Details")
        st.write("""
        Cellula Technologies Intern Project - Teeth Classification
        
        Using deep learning to classify various oral health conditions
        from dental images with high accuracy.
        """)
        
        st.subheader("Technologies Used")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write("- PyTorch")
            st.write("- ResNet50")
        with col2:
            st.write("- Streamlit")
            st.write("- Torchvision")
        with col3:
            st.write("- Pillow")
            st.write("- NumPy")


if __name__ == "__main__":
    main()
