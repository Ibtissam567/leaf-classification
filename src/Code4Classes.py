"""
Classification de feuilles d'arbres par CNN
CNN simple — classification sur 4 classes

Auteur : Ibtissam EDDADSI — ENSEM Nancy (ISN, Systèmes Autonomes)
"""
import time
from tensorflow import keras
import numpy as np
from keras import layers
import matplotlib.pyplot as plt

directory = r"YOUR_PATH_TO_THE_DATASET"

dataset = keras.utils.image_dataset_from_directory(
    directory,
    image_size=(175, 175)
    )


dataset = dataset.unbatch() 
#==============================================================================
# unbatch pour faire le split ensuite
#==============================================================================


train_ds, val_test_ds = keras.utils.split_dataset(dataset, left_size=0.7)
val_ds, test_ds = keras.utils.split_dataset(val_test_ds, left_size=0.66)
#==============================================================================
# train_ds (70%) / val_ds (20%) / test_ds (10%)
#==============================================================================



# images et labels
for images, labels in train_ds.take(1):
    print("Shape Im :",images.shape, "Type Im :",type(images))
    print("Shape lab :",labels.shape, "Type lab :",type(labels))
#==============================================================================
#les images et labels ne sont pas des tableaux numpy mais des tenseurs
#==============================================================================
#==============================================================================
# conversion des images et labels en tableaux numpy
#==============================================================================

def d2n(ds):
    x = []
    l = []
    for image, label in ds:
        im = image.numpy()
        im = np.expand_dims(im, axis=0)
        
        la = label.numpy()
        la = np.expand_dims(la, axis=0)
        
        x.append(im)
        l.append(la)
        
    return np.concatenate(x), np.concatenate(l)


x_train, y_train = d2n(train_ds)
x_val, y_val     = d2n(val_ds)
x_test, y_test   = d2n(test_ds)


print('Dim de x_train : ', x_train.shape)
print('Dim de y_train : ', y_train.shape)
print('Dim de x_val : ', x_val.shape)
print('Dim de y_val : ', y_val.shape)
print('Dim de x_test : ', x_test.shape)
print('Dim de y_test : ', y_test.shape)

#normalisation entre 0 et 1
x_train = x_train.astype("float32")/255
x_val = x_val.astype("float32")/255
x_test = x_test.astype("float32")/255

#Conversion des labels en vecteur binaire au lieu des entiers
y_train = keras.utils.to_categorical(y_train, num_classes=4)
y_val = keras.utils.to_categorical(y_val, num_classes=4)
y_test = keras.utils.to_categorical(y_test, num_classes=4)


#affichage de l'image
plt.imshow(x_train[5])
plt.show()

start = time.perf_counter()

model = keras.Sequential(

    [

        layers.Conv2D(
        20,
        kernel_size = (2,2),
        strides=(1, 1),
        activation='relu',
        input_shape = (175,175,3), # 3 canaux pour couleurs
        padding="valid"),

        layers.MaxPooling2D(
        pool_size=(2, 2)),
        

        layers.Flatten(),

        layers.Dense(4, activation = "softmax") 
        # il y a 4 classes

    ]
)

model.compile(
    optimizer="adam",
    loss= "categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(
    x_train,
    y_train,
    batch_size=32,
    epochs=20,
    verbose="auto",
    callbacks=None,
    validation_data=(x_val, y_val)
)


end = time.perf_counter()
t = end - start

eval = model.evaluate(
    x_test,
    y_test
)

print("la précision est de : " ,eval)
print("temps : " ,t)
        

