from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
from PIL import Image
import numpy as np
import tensorflow as tf
import logging
import os

# ---------------------------
# Setup Logging
# ---------------------------
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# ---------------------------
# Load TFLite Model
# ---------------------------
try:
    interpreter = tf.lite.Interpreter(model_path="model.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    logger.info("✅ Model loaded successfully")
except Exception as e:
    logger.error(f"❌ Failed to load model: {e}")
    exit(1)

# ---------------------------
# Load Labels
# ---------------------------
try:
    with open("labels.txt", "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    logger.info(f"✅ Labels loaded: {class_names}")
except Exception as e:
    logger.error(f"❌ Failed to load labels: {e}")
    class_names = ["Class 0", "Class 1"]  # fallback

# ---------------------------
# /start Command
# ---------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logger.info(f"User {update.effective_user.id} started the bot")
    await update.message.reply_text(
        "Send me a chest X-ray image and I'll analyze it.\n\n"
        "This pneumonia detector bot is created by Abdurahman!"
    )

# ---------------------------
# Image Handler
# ---------------------------
async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        user_id = update.effective_user.id
        logger.info(f"User {user_id} sent an image")
        
        # Download image to local file
        file = await update.message.photo[-1].get_file()
        input_path = f"input_{user_id}.jpg"
        await file.download_to_drive(input_path)
        logger.info("✅ Image downloaded")

        # Preprocess
        img = Image.open(input_path).convert("RGB").resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        logger.info("✅ Image preprocessed")

        # Run inference
        interpreter.set_tensor(input_details[0]['index'], img_array)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0]
        logger.info(f"✅ Inference completed: {prediction}")

        class_id = np.argmax(prediction)
        confidence = float(prediction[class_id])

        # Clean up downloaded file
        if os.path.exists(input_path):
            os.remove(input_path)

        # Send result
        await update.message.reply_text(
            f"📊 Prediction: *{class_names[class_id]}*\n"
            f"🔥 Confidence: *{confidence:.2%}*",
            parse_mode="Markdown"
        )
        logger.info(f"✅ Result sent to user {user_id}")

    except Exception as e:
        logger.error(f"❌ Error processing image: {e}")
        await update.message.reply_text(
            "❌ Sorry, I encountered an error processing your image. Please try again."
        )

# ---------------------------
# Error Handler
# ---------------------------
async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logger.error(f"Update {update} caused error {context.error}")
    if update.effective_message:
        await update.effective_message.reply_text(
            "❌ An error occurred. Please try again later."
        )

# ---------------------------
# Run App
# ---------------------------
def main():
    # Check if files exist
    if not os.path.exists("model.tflite"):
        logger.error("❌ model.tflite file not found!")
        return
        
    if not os.path.exists("labels.txt"):
        logger.error("❌ labels.txt file not found!")
        return

    app = ApplicationBuilder().token("8479561214:AAH0p_Et3HBevfipHa9obWErtWyZXAVW8SQ").build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_image))
    app.add_error_handler(error_handler)

    logger.info("🤖 Bot starting...")
    app.run_polling()

# ---------------------------
# Entry - FIXED THE TYPO!
# ---------------------------
if __name__ == "__main__":  # Fixed from __main_ to __main__
    main()