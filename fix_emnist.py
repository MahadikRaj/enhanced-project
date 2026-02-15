import os
import shutil
from pathlib import Path

def clean_emnist_cache():
    # Standard location for emnist cache on Windows/Linux
    home = Path.home()
    cache_dir = home / ".cache" / "emnist"
    
    print(f"🔍 Looking for EMNIST cache at: {cache_dir}")
    
    if cache_dir.exists():
        try:
            # Delete the entire folder to ensure a fresh start
            shutil.rmtree(cache_dir)
            print("✅ Corrupted cache deleted successfully.")
            print("You can now re-run 'train_alphabet.py'. It will download the file again.")
        except Exception as e:
            print(f"❌ Error deleting cache: {e}")
            print("Please try deleting the folder manually.")
    else:
        print("⚠️ Cache directory not found. The issue might be elsewhere.")
        print("Try running the training script again to see if it downloads now.")

if __name__ == "__main__":
    clean_emnist_cache()