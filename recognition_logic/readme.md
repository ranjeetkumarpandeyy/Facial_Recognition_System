# Facial Recognition System - CodeClause Internship

## Project Overview
This project is developed as part of the **CodeClause Artificial Intelligence Internship**. The system is designed to identify and verify faces in real-time video streams using pre-trained models.

## Features
* **Real-time Detection**: Uses OpenCV to capture video from the webcam.
* **Face Identification**: Uses the `face_recognition` library and `dlib` to match faces against a pre-defined dataset.
* **User Specific**: Currently configured to recognize "Ranjeet Kumar Pandey" based on images in the dataset.

## Technologies Used
* **Python 3.11.7**: Main programming language.
* **OpenCV**: For image processing and camera handling.
* **Dlib**: For high-level facial landmark detection and feature extraction.
* **Face Recognition Library**: For comparing face encodings.

## Project Structure
- `dataset/ranjeet/`: Contains training images (`img1.jpeg`, `img2.jpeg`, etc.).
- `face_recognition.py`: The main Python script to run the system.
- `requirements.txt`: List of dependencies needed.

## Setup and Installation
1. **Install CMake**: Required for building dlib.
   ```bash
   pip install cmake