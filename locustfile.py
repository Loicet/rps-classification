
from locust import HttpUser, task, between
import os
import random


class RPSUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        self.image_folder = "test_images"

        self.images = [
            os.path.join(self.image_folder, image)
            for image in os.listdir(self.image_folder)
            if image.lower().endswith((".jpg", ".jpeg", ".png"))
        ] if os.path.exists(self.image_folder) else []

    @task
    def predict_image(self):
        if not self.images:
            return

        image_path = random.choice(self.images)

        with open(image_path, "rb") as image:
            self.client.post(
                "/predict",
                files={
                    "file": (
                        os.path.basename(image_path),
                        image,
                        "image/jpeg"
                    )
                },
                name="/predict",
                timeout=30
            )
