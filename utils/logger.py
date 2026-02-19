import os
import time

class Logger:
    def __init__(self, log_dir):
        self.log_path = os.path.join(log_dir, f"train_{int(time.time())}.log")
        os.makedirs(log_dir, exist_ok=True)

    def log(self, message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"
        print(formatted_message)
        with open(self.log_path, "a") as f:
            f.write(formatted_message + "\n")