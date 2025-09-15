import tensorflow as tf
import numpy as np
from PIL import Image
from tkinter import Tk, filedialog
import matplotlib.pyplot as plt

# أسماء الأصناف (Fashion-MNIST)
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# تحميل 3 نماذج
model1 = tf.keras.models.load_model(r"FashionMnistModel\models\fashion_mnist1.h5")
model2 = tf.keras.models.load_model(r"FashionMnistModel\models\fashion_mnist2.h5")
model3 = tf.keras.models.load_model(r"FashionMnistModel\models\fashion_mnist3.h5")

# دالة تجهيز الصورة
def prepare_image(image_path):
    img = Image.open(image_path).convert("L")  # تحويل إلى grayscale
    img = img.resize((28, 28))                # تغيير الحجم
    img_array = np.array(img)

    # عكس الألوان (لتناسب بيانات Fashion-MNIST)
    img_array = 255 - img_array

    # تطبيع
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

# اختيار الصورة
Tk().withdraw()
image_path = filedialog.askopenfilename(
    title="اختر صورة لاختبار الموديلات",
    filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")]
)

if image_path:
    print(f"✅ الصورة المختارة: {image_path}")

    # تجهيز الصورة
    img_ready = prepare_image(image_path)

    # تنبؤ الموديلات
    pred1 = model1.predict(img_ready)
    label1 = np.argmax(pred1)

    pred2 = model2.predict(img_ready)
    label2 = np.argmax(pred2)

    pred3 = model3.predict(img_ready)
    label3 = np.argmax(pred3)

    # عرض الصورة مع النتائج
    img_display = Image.open(image_path)
    plt.imshow(img_display, cmap="gray")
    plt.axis("off")
    plt.title(
        f"Model1: {class_names[label1]}\n"
        f"Model2: {class_names[label2]}\n"
        f"Model3: {class_names[label3]}"
    )
    plt.show()
else:
    print("⚠ لم يتم اختيار أي صورة.")
