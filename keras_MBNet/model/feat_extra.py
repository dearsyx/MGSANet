from __future__ import print_function
from __future__ import absolute_import
from __future__ import division
from keras.layers import *
from keras import backend as K
from .FixedBatchNormalization import FixedBatchNormalization
from .MI import *

def identity_block(input_tensor, input_tensor_mix,kernel_size, filters, stage, block, dila=(1, 1), modality ='',noadd = True,trainable=True):
    nb_filter1, nb_filter2, nb_filter3 = filters

    if K.image_dim_ordering() == 'tf':
        bn_axis = 3
    else:
        bn_axis = 1

    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    x = Convolution2D(nb_filter1, (1, 1), name=conv_name_base + '2a'+modality, trainable=trainable)(input_tensor_mix)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2a'+modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter2, (kernel_size, kernel_size), dilation_rate=dila, padding='same',
                      name=conv_name_base + '2b'+modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2b'+modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter3, (1, 1), name=conv_name_base + '2c'+modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2c'+modality)(x)
    #add in the DMAF block
    if noadd:
        return x,input_tensor
    #normal
    x = Add()([x, input_tensor])
    x = Activation('relu')(x)
    return x


def conv_block(input_tensor, input_tensor_mix,kernel_size, filters, stage, block, strides=(2, 2), dila=(1, 1), modality ='',noadd = True,trainable=True):
    nb_filter1, nb_filter2, nb_filter3 = filters
    if K.image_dim_ordering() == 'tf':
        bn_axis = 3
    else:
        bn_axis = 1

    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    x = Convolution2D(nb_filter1, (1, 1), strides=strides, name=conv_name_base + '2a'+modality, trainable=trainable)(
        input_tensor_mix)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2a'+modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter2, (kernel_size, kernel_size), dilation_rate=dila, padding='same',
                      name=conv_name_base + '2b'+modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2b'+modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter3, (1, 1), name=conv_name_base + '2c'+modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2c'+modality)(x)

    shortcut = Convolution2D(nb_filter3, (1, 1), strides=strides, name=conv_name_base + '1'+modality, trainable=trainable)(
        input_tensor)
    shortcut = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '1'+modality)(shortcut)
    #add in the DMAF block
    if noadd:
        return x,shortcut
    #normal
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

def fe_ex(img_input_rgb,img_input_lwir,bn_axis,trainable):

    print('Froze the first two stage layers')
    x = ZeroPadding2D((3, 3))(img_input_rgb)
    x_lwir = ZeroPadding2D((3, 3))(img_input_lwir)
    x = Convolution2D(64, (7, 7), strides=(2, 2), name='conv1', trainable = trainable)(x)
    x_lwir = Convolution2D(64, (7, 7), strides=(2, 2), name='conv1_lwir', trainable = trainable)(x_lwir)
    x = FixedBatchNormalization(axis=bn_axis, name='bn_conv1')(x)
    x_lwir = FixedBatchNormalization(axis=bn_axis, name='bn_conv1_lwir')(x_lwir)
    x = Activation('relu')(x)
    x_lwir = Activation('relu')(x_lwir)

    x = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
    x_lwir = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x_lwir)

    x = conv_block(x, x, 3, [64, 64, 256], stage=2, block='a', strides=(1, 1),modality='', noadd = False,trainable = trainable)
    x_lwir = conv_block(x_lwir, x_lwir, 3, [64, 64, 256], stage=2, block='a', strides=(1, 1), modality='_lwir',noadd = False,trainable=trainable)

    x = identity_block(x, x, 3, [64, 64, 256], stage=2, block='b', modality='', noadd = False,trainable = trainable)
    x_lwir = identity_block(x_lwir, x_lwir, 3, [64, 64, 256], stage=2, block='b',  modality='_lwir',noadd = False,trainable=trainable)

    stage2_rgb = identity_block(x, x, 3, [64, 64, 256], stage=2, block='c',modality='',noadd = False,  trainable = trainable)
    stage2_lwir = identity_block(x_lwir, x_lwir, 3, [64, 64, 256], stage=2, block='c',  modality='_lwir',noadd = False,trainable=trainable)

    mu_rgb,mu_depth,logvar_rgb,logvar_depth = Mutual_info_reg(stage2_rgb, stage2_lwir,stage=4,modality='lwir',trainable=trainable)
    return mu_rgb,mu_depth,logvar_rgb,logvar_depth,stage2_rgb,stage2_lwir