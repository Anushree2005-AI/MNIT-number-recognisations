import numpy as np
import cv2
import joblib
import streamlit as st
from tensorflow.keras.datasets import mnist
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

@st.cache_resource
def train_mnist_model():
    """Train and cache MNIST model"""
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Use the original MNIST data as-is (already properly processed)
    X_train = X_train.reshape(len(X_train), -1) / 255.0
    X_test = X_test.reshape(len(X_test), -1) / 255.0
    
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=42,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2
    )
    model.fit(X_train, y_train)
    
    # Test accuracy
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    joblib.dump(model, "mnist_model_fixed.pkl")
    return model, acc

def preprocess_uploaded_image(img):
    """Preprocess uploaded image to match MNIST characteristics"""
    # Resize to 28x28
    if img.shape != (28, 28):
        img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Convert to float
    img = img.astype(np.float32)
    
    # Determine if we need to invert
    border_pixels = np.concatenate([img[0,:], img[-1,:], img[:,0], img[:,-1]])
    border_mean = np.mean(border_pixels)
    
    st.write(f"🔍 Background brightness: {border_mean:.1f}")
    
    if border_mean > 127:
        st.write("🔄 Inverting image (white background detected)")
        img = 255 - img
    else:
        st.write("✅ Keeping image (black background detected)")
    
    # Normalize to 0-1 range
    img = img / 255.0
    
    # Apply very slight blur
    img = cv2.GaussianBlur(img, (1, 1), 0.5)
    
    # Ensure values are in [0, 1]
    img = np.clip(img, 0, 1)
    
    return img

# Load or train model
try:
    model = joblib.load("mnist_model_fixed.pkl")
    acc = None
    st.sidebar.success("✅ Model loaded successfully!")
except FileNotFoundError:
    st.sidebar.info("🔄 Training model...")
    model, acc = train_mnist_model()
    st.sidebar.success(f"✅ Model trained! Accuracy: {acc:.3f}")

# Streamlit UI
st.title("🔢 MNIST Digit Recognition")
st.markdown("Upload an image of a handwritten digit (0-9)")

uploaded_file = st.file_uploader("Choose an image file", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    
    if original_img is not None:
        st.success("✅ Image loaded successfully!")
        
        # Display images side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📤 Original")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(original_img, cmap='gray')
            ax.set_title(f"Size: {original_img.shape}")
            ax.axis('off')
            st.pyplot(fig)
        
        # Preprocess
        with st.spinner("Processing image..."):
            processed_img = preprocess_uploaded_image(original_img)
        
        with col2:
            st.subheader("🔧 Processed")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(processed_img, cmap='gray')
            ax.set_title("Ready for model")
            ax.axis('off')
            st.pyplot(fig)
        
        # Make prediction
        flat_img = processed_img.reshape(1, -1)
        
        with st.spinner("Analyzing digit..."):
            prediction = model.predict(flat_img)[0]
            probabilities = model.predict_proba(flat_img)[0]
        
        # Display results
        st.subheader("🎯 Prediction Result")
        
        result_col1, result_col2 = st.columns([1, 2])
        
        with result_col1:
            # Show the digit
            st.metric(
                label="**Predicted Digit**", 
                value=f"{prediction}",
                delta=f"{probabilities[prediction]:.1%} confidence"
            )
            
            # Simple confidence indicator
            confidence = probabilities[prediction]
            if confidence > 0.7:
                st.success("High confidence")
            elif confidence > 0.4:
                st.info("Medium confidence")
            else:
                st.warning("Low confidence")
        
        with result_col2:
            # Simple bar chart
            fig, ax = plt.subplots(figsize=(8, 3))
            digits = range(10)
            colors = ['red' if i == prediction else 'blue' for i in digits]
            bars = ax.bar(digits, probabilities, color=colors, alpha=0.7)
            
            ax.set_xlabel('Digit')
            ax.set_ylabel('Probability')
            ax.set_title('Confidence Scores')
            ax.set_xticks(digits)
            ax.set_ylim(0, 1)
            
            # Add values on bars
            for bar, prob in zip(bars, probabilities):
                height = bar.get_height()
                if prob > 0.1:
                    ax.text(bar.get_x() + bar.get_width()/2, height + 0.02,
                           f'{prob:.2f}', ha='center', va='bottom', fontsize=9)
            
            st.pyplot(fig)
        
        # Show top 3 guesses
        st.subheader("🏆 Top Guesses")
        sorted_indices = np.argsort(probabilities)[::-1]
        
        cols = st.columns(3)
        for i, idx in enumerate(sorted_indices[:3]):
            with cols[i]:
                prob = probabilities[idx]
                if i == 0:
                    st.metric(label="🥇 1st", value=f"Digit {idx}", delta=f"{prob:.3f}")
                elif i == 1:
                    st.metric(label="🥈 2nd", value=f"Digit {idx}", delta=f"{prob:.3f}")
                else:
                    st.metric(label="🥉 3rd", value=f"Digit {idx}", delta=f"{prob:.3f}")

    else:
        st.error("❌ Could not read the image file.")

else:
    st.info("👆 Please upload an image file to get started")
    
    # Simple tips
    st.subheader("💡 Tips for better accuracy:")
    st.write("""
    - Use **dark digits** on **white background**
    - Make sure the digit is **centered**
    - Ensure **good contrast**
    - Avoid blurry or faint images
    - The digit should fill most of the image
    """)

# Footer
st.markdown("---")
st.markdown("*MNIST Digit Recognition App*")