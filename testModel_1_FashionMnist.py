import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


# تحميل بيانات Fashion-MNIST للاختبار
(_, _), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# تطبيع القيم (Normalization)
x_test = x_test / 255.0  

# تحميل الموديل المدرب
model = tf.keras.models.load_model(r"FashionMnistModel\models\fashion_mnist1.h5")

# أسماء الأصناف (10 أصناف)
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", 
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# اختيار صورة عشوائية من بيانات الاختبار
index = np.random.randint(0, len(x_test))
img = x_test[index]
true_label = y_test[index]

# إعادة تشكيل الصورة لتتناسب مع الموديل
img_reshaped = img.reshape(1, 28, 28)

# التنبؤ
prediction = model.predict(img_reshaped)
predicted_label = np.argmax(prediction)

# عرض النتيجة
plt.imshow(img, cmap="gray")
plt.title(f"True: {class_names[true_label]}\nPredicted: {class_names[predicted_label]}")
plt.axis("off")
plt.show()
