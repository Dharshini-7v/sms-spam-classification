import requests
import zipfile
import io
import os

def download_dataset():
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    
    # Get current script directory
    base_dir = os.path.dirname(__file__)
    
    if response.status_code == 200:
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(base_dir)
        print(f"Dataset extracted successfully to {base_dir}.")
        
        # The file is typically named 'SMSSpamCollection'
        target_file = os.path.join(base_dir, "SMSSpamCollection")
        if os.path.exists(target_file):
            print("Found SMSSpamCollection file.")
        else:
            print("Warning: SMSSpamCollection not found in zip.")
    else:
        print(f"Failed to download. Status code: {response.status_code}")

if __name__ == "__main__":
    download_dataset()
