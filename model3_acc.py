import tensorflow as tf

# تحميل بيانات Fashion-MNIST
(_, _), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# تطبيع القيم
x_test = x_test / 255.0  

# إعادة تشكيل الصور لتناسب الموديل (لو كان CNN أضف بعد القناة)
x_test = x_test.reshape(-1, 28, 28, 1)

# تحميل الموديل
# model = tf.keras.models.load_model("fashion_mnist3.h5")
model = tf.keras.models.load_model(r"FashionMnistModel\models\fashion_mnist3.h5")


# تقييم الموديل على بيانات الاختبار
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)

print(f"\n✅ دقة النموذج على بيانات الاختبار: {test_acc * 100:.2f}%")
