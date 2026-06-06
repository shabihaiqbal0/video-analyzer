import streamlit as st
import cv2
import tempfile
import os
import base64
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

st.set_page_config(page_title="AI Video Analyzer")

st.title("🎥 AI Video Analyzer")
st.write("Upload an MP4 video and get AI-powered scene descriptions.")

uploaded_file = st.file_uploader(
    "Upload Video",
    type=["mp4"]
)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(
            image_file.read()
        ).decode("utf-8")

if uploaded_file:

    st.video(uploaded_file)

    temp_video = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    )

    temp_video.write(uploaded_file.read())
    video_path = temp_video.name

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_interval = int(fps * 3)

    frame_count = 0
    saved_frames = []

    frame_folder = "frames"
    os.makedirs(frame_folder, exist_ok=True)

    st.info("Extracting frames...")

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_count % frame_interval == 0:

            frame_path = os.path.join(
                frame_folder,
                f"frame_{frame_count}.jpg"
            )

            cv2.imwrite(frame_path, frame)

            saved_frames.append(frame_path)

        frame_count += 1

    cap.release()

    st.success(
        f"{len(saved_frames)} frames extracted."
    )

    descriptions = []

    st.info("Analyzing frames with AI...")

    for i, frame_path in enumerate(saved_frames):

        with st.spinner(
            f"Analyzing Frame {i+1}"
        ):

            base64_image = encode_image(frame_path)

            response = client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text":
                                "Describe what is happening in this image in one short paragraph."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url":
                                    f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ]
            )

            description = response.choices[0].message.content

            descriptions.append(description)

            st.image(
                frame_path,
                caption=f"Frame {i+1}",
                use_container_width=True
            )

            st.write(description)

    st.success("Generating Final Summary...")

    combined_text = "\n".join(descriptions)

    summary_response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content":
                f"""
                These are descriptions from different frames of a video.

                {combined_text}

                Create a concise overall summary of the video.
                """
            }
        ]
    )

    final_summary = (
        summary_response
        .choices[0]
        .message
        .content
    )

    st.subheader("📋 Final Video Summary")

    st.write(final_summary)