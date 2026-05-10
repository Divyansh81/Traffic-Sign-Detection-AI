# Traffic Sign Detection

## Project Overview
This project involves building a Convolutional Neural Network (CNN) to classify images of traffic signs into 43 distinct categories (GTSRB dataset). It is a critical component for autonomous driving systems to ensure adherence to traffic rules.

## Project Structure
- `Traffic.ipynb`: Jupyter Notebook containing data downloading, preprocessing, CNN model training, and evaluation.
- `traffic_sign_classifier.h5`: Saved trained model.
- `app.py`: Interactive Streamlit web application for real-time inference.
- `1.png`, `2.png`: Sample images for demonstration.

## Screenshots
<p align="center">
  <img src="Screenshot_1%20(1).png" alt="App Screenshot 1" width="800"/>
  <br><br>
  <img src="Output_1.png" alt="App Screenshot 2" width="800"/>
  <br><br>
  <img src="Output_2.png" alt="App Screenshot 3" width="800"/>
</p>

## Installation & Setup
1. Clone the repository:
   ```bash
   git clone <your-repository-url>
   cd <repository-folder>
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Web App:**
   ```bash
   streamlit run app.py
   ```

4. Or run the Jupyter Notebook:
   ```bash
   jupyter notebook Traffic.ipynb
   ```
