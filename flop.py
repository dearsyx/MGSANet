import tensorflow as tf
import keras.backend as K
from keras_MBNet import config
from keras_MBNet.model.MBNetModel import MBNetModel
import os

import tensorflow.keras as keras
import tensorflow.keras.layers as layers


def stats_graph():
    # 必须要下面这行代码
    tf.compat.v1.disable_eager_execution()
    print(tf.__version__)
    sess = tf.compat.v1.Session()
    graph = sess.graph
    flops = tf.compat.v1.profiler.profile(graph, options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation())
    params = tf.compat.v1.profiler.profile(graph,
                                           options=tf.compat.v1.profiler.ProfileOptionBuilder.trainable_variables_parameter())
    print('GFLOPs: {};    Trainable params: {}'.format(flops.total_float_ops / 1000000000.0, params.total_parameters))


def freeze_session(session, keep_var_names=None, output_names=None, clear_devices=True):
    graph = session.graph
    with graph.as_default():
        freeze_var_names = list(
            set(v.op.name for v in tf.compat.v1.global_variables()).difference(keep_var_names or []))
        output_names = output_names or []
        output_names += [v.op.name for v in tf.compat.v1.global_variables()]
        input_graph_def = graph.as_graph_def()
        if clear_devices:
            for node in input_graph_def.node:
                node.device = ""
        frozen_graph = tf.graph_util.convert_variables_to_constants(
            session, input_graph_def, output_names, freeze_var_names)
        return frozen_graph


def load_pb(pb):
    with tf.io.gfile.GFile(pb, "rb") as f:
        graph_def = tf.compat.v1.GraphDef()
        graph_def.ParseFromString(f.read())
    with tf.Graph().as_default() as graph:
        tf.import_graph_def(graph_def, name='')
        return graph


def create_model(num_class):
    # 测试FLOPs时使用下面的模型定义方式
    pretrained_model = keras.applications.MobileNetV2(
        input_tensor=tf.compat.v1.placeholder('float32', shape=(1, 224, 224, 3)),
        include_top=False,  # 去掉网络结构的最后一层
        weights='imagenet',  # 参数为None从头开始训练,为'imagenet'从已训练好的模型开始训练
        pooling='avg')
    pretrained_model.trainable = True  # 是否冻结网络（冻结网络参数不更新）, 为trainable=True时，参数更新
    model = keras.Model(inputs=pretrained_model.inputs, outputs=pretrained_model.outputs)
    model.summary()
    return model


def main():
    run_meta = tf.RunMetadata()
    with tf.Session(graph=tf.Graph()) as sess:
        K.set_session(sess)
        C = config.Config()
        model = MBNetModel()
        model.initialize(C)
        data_path = '/data/code/dataset/kaist/kaist_test/night/visible'
        val_data = os.listdir(data_path)
        model.creat_MBNet_model(C, val_data, phase='inference')
        m = model.model_all
        frozen_graph = freeze_session(K.get_session(), output_names=[out.op.name for out in m.outputs])

        with tf.io.gfile.GFile('graph.pb', "wb") as f:
            f.write(frozen_graph.SerializeToString())

        g2 = load_pb('./graph.pb')
        with g2.as_default():
            flops = tf.compat.v1.profiler.profile(g2,
                                                  options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation())
            print('FLOP after freezing {} GFLOPS'.format(float(flops.total_float_ops) * 1e-9))


def main2():
    C = config.Config()
    model = MBNetModel()
    model.initialize(C)
    stats_graph()


if __name__ == "__main__":
    main()
