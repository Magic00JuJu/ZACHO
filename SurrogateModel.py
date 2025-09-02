import numpy as np
import datetime
import theano

floatX = theano.config.floatX
import random
import tensorflow as tf
import csv
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import scale
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
tf.compat.v1.disable_eager_execution()


def InitialData(keyword):
    """读入未加固电路的三个目标值"""
    with open(initial_data_path, 'r', encoding='utf-8') as f_in:
        lines = f_in.readlines()
        data = 0
        for line in lines:
            if keyword in line:
                data = line.split(':')[-1].strip()
            else:
                pass
    return data


def ga_encoding(num):
    """GA对初始w,b进行编码"""
    # 实际上不就是初始化NN参数吗
    temp = []
    for j in range(num):
        temp.append(round(random.uniform(-1, 1), 8))

    return temp


def add_layer(inputs, Weights, biases, activation_function=None):
    """神经网络的前向计算"""
    # add one more layer and return the output of this layer
    Wx_plus_b = tf.matmul(inputs, Weights) + biases
    if activation_function is None:
        outputs = Wx_plus_b
    else:
        outputs = activation_function(Wx_plus_b)
    return outputs


# BP训练的输入输出本身就是降维/归一化后的值
def bp_train(individual):
    xs = tf.compat.v1.placeholder(tf.float32, [None, input_size])
    ys = tf.compat.v1.placeholder(tf.float32, [None, output_size])
    w1 = []
    for i in range(input_size):
        a1 = individual[Hidden * i:Hidden * i + Hidden]  # [0:50]
        w1.append(a1)
    w2 = []
    for i in range(Hidden):
        a2 = individual[input_size * Hidden + output_size * i:input_size * Hidden + output_size * (i + 1)]
        w2.append(a2)  # [50:65]
    b1 = individual[NUM - (Hidden + output_size):NUM - output_size]
    b2 = individual[NUM - output_size:NUM]  # 初始化完毕
    Weights_1 = tf.Variable(tf.cast(np.mat(w1), dtype=tf.float32), name='Weights_1')
    biases_1 = tf.Variable(tf.cast(np.mat(b1), dtype=tf.float32), name='biases_1')
    Weights_2 = tf.Variable(tf.cast(np.mat(w2), dtype=tf.float32), name='Weights_2')
    biases_2 = tf.Variable(tf.cast(np.mat(b2), dtype=tf.float32), name='biases_2')

    # 3.定义神经层：隐藏层和预测层
    l1 = add_layer(xs, Weights_1, biases_1, activation_function=tf.tanh)
    # l1 = add_layer(xs, Weights_1, biases_1, activation_function=tf.nn.softsign)
    prediction = add_layer(l1, Weights_2, biases_2, activation_function=None)

    # 4.定义 loss 表达式
    loss = tf.reduce_mean(tf.reduce_sum(tf.square(ys - prediction), axis=1))
    # 5.选择 optimizer 使 loss 达到最小
    # 这一行定义了用什么方式去减少 loss，学习率是 0.1
    # train_step = tf.train.AdamOptimizer(0.1).minimize(loss)
    train_step = tf.compat.v1.train.AdamOptimizer(learning_rate=learning_rate).minimize(loss)
    init = tf.compat.v1.global_variables_initializer()

    sess = tf.compat.v1.Session()
    # 上面定义的都没有运算，直到 sess.run 才会开始运算

    sess.run(init)

    saver = tf.compat.v1.train.Saver()
    model_path = rf"/export01/jfzhu/Code/MultObjectRL/MORL_BP/morl/JuJuData/{file_name}/tf_model/{file_name}_bp_model.ckpt"

    # 迭代 IterationTime 次学习，sess.run optimizer
    accuracy_train = [0, 0, 0]
    accuracy_test = [0, 0, 0]
    itera = 0
    # 但凡训练到对应次数就暂停
    while ((accuracy_train[0] < 0.96 or accuracy_train[1] < 0.96 or accuracy_train[2] < 0.96 or
            accuracy_test[0] < 0.96 or accuracy_test[1] < 0.96 or accuracy_test[2] < 0.96) and itera != IterationTime):
        sess.run(train_step, feed_dict={xs: train_x, ys: train_y_tf})
        error = sess.run(loss, feed_dict={xs: train_x, ys: train_y_tf})
        itera += 1

        if itera > 10000 and itera % 100 == 0:
            train_prediction = sess.run(prediction, feed_dict={xs: train_x})
            test_prediction = sess.run(prediction, feed_dict={xs: test_x})
            # 将数据反归一化计算准确度
            train_pre_true = ss.inverse_transform(train_prediction)
            test_pre_true = ss.inverse_transform(test_prediction)
            accuracy_train = y_acc(train_y, train_pre_true)
            accuracy_test = y_acc(test_y, test_pre_true)
            if (accuracy_train[0] > 0.96 and accuracy_train[1] > 0.96 and accuracy_train[2] > 0.96 and
                    accuracy_test[0] > 0.96 and accuracy_test[1] > 0.96 and accuracy_test[2] > 0.96):
                notes.append('itera is %s' % itera)
                notes.append('accuracy of train is %s' % accuracy_train)
                notes.append('accuracy of test is %s' % accuracy_test)

        if itera > 10000 and itera % 1000 == 0:
            print('itera:      ', itera)
            print(accuracy_train)
            print(accuracy_test)

    print('itera:      ', itera)
    print(accuracy_train)
    print(accuracy_test)
    notes.append('itera is %s' % itera)
    notes.append('accuracy of train is %s' % accuracy_train)
    notes.append('accuracy of test is %s' % accuracy_test)
    # 保存模型

    saver.save(sess, model_path)

    w1 = Weights_1.eval(session=sess).tolist()
    w2 = Weights_2.eval(session=sess).tolist()
    b1 = biases_1.eval(session=sess).tolist()
    b2 = biases_2.eval(session=sess).tolist()
    return w1, w2, b1, b2, accuracy_train, accuracy_test


def y_acc(y_test, y_pred):
    if len(list(y_test)) != len(list(y_pred)):
        print("ERROR : the length of 2 list doesn't equal! \n")
    else:
        length = len(list(y_test))
        delta = abs(np.array(y_test) - np.array(y_pred))
        #        print(delta)
        #        err1 = delta[0] / y_test[0]
        #        print(err1)
        error = []
        for i in range(length):
            error.append(delta[i] / abs(np.array(y_test[i])))
        #       print('error:\n',error)
        acc_total = 1 - np.array(error)
        #      print('acc_total: \n', acc_total)
        acc = acc_total.mean(axis=0)
        acc = acc.squeeze()
        return acc


# 读CSv文件获取数据
def get_data(path):
    xs_column = []
    ys_column = []
    with open(path, 'r') as file:
        reader = csv.reader(file)
        for row1 in reader:
            row = list(map(float, row1))
            xs = []
            for i in range(input_size):
                xs.append(row[i])
            xs_column.append(xs)
            ys = []
            for i in range(input_size, input_size + output_size):
                ys.append(row[i])
            ys_column.append(ys)
    return np.mat(xs_column), np.mat(ys_column)


notes_history = []

# file_list = ['s1423','s5378','s9234','s13207','s15850','s35932','s38417','s38584']
file_list = ['s5378']
for file_name in file_list:

    # file_name =  's5378'
    # PCA_n_list = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
    PCA_n = 0.7
    # for PCA_n in PCA_n_list:
    com_a = 7
    notes = [file_name, 'com_a  is  %s' % com_a, 'PCA_n  is  %s' % PCA_n]
    start_time = datetime.datetime.now()
    # data_set_path读入分层后的加固方案与对应目标值
    data_set_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/BPNSGA/{file_name}/{file_name}_bp.csv'
    initial_data_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/BPNSGA/{file_name}/{file_name}_initial.txt'
    initial_power = float(InitialData('Power'))
    initial_area = float(InitialData('Area'))
    input_size = int(InitialData('total DFF'))
    Seed = 3
    output_size = 3
    # 定义输出文件位置
    PCA_result_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/morl/JuJuData/{file_name}/PCA/{file_name}_PCA.csv'
    # 训练的BP的注释文件
    notes_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/morl/JuJuData/{file_name}/tf_model/notes.txt'
    PCA_comp_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/morl/JuJuData/{file_name}/PCA/{file_name}_PCA_comp.csv'
    PCA_mean_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/morl/JuJuData/{file_name}/PCA/{file_name}_PCA_mean.csv'

    X, y = get_data(data_set_path)

    # feature normalization (feature scaling)
    # X_scaler = StandardScaler()
    # x = X_scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=PCA_n, svd_solver='full')
    # 保证降维后的数据保持90%的信息，实际上PCA_n
    # PCA对数据集X给出的加固方案进行降维
    # pca.fit(x)
    pca.fit(np.asarray(X))
    PCA_result = pca.transform(np.asarray(X))
    # comp是主成分对应的特征向量
    comp = pca.components_
    pca_mean = pca.mean_
    comp_inv = np.linalg.pinv(comp)
    print('%s initial DFF quantity %s , PCA result is %s' % (file_name, X.shape[1], len(PCA_result[0])))
    notes.append('%s initial DFF quantity %s , PCA result is %s' % (file_name, X.shape[1], len(PCA_result[0])))
    # input_size就是网络真正的输入维度
    input_size = len(PCA_result[0])
    print(input_size)
    np.savetxt(PCA_comp_path, comp, delimiter=', ', fmt='%f')
    np.savetxt(PCA_mean_path, pca_mean, delimiter=', ', fmt='%f')

    # BP
    ss = StandardScaler()

    # train_x, test_x, train_y, test_y = train_test_split(PCA_result, y, test_size=.2, random_state=Seed)
    train_x, test_x, train_y, test_y = train_test_split(PCA_result, y, test_size=.2, random_state=Seed)
    # 归一化，也就是说实际上BP预测值为归一化的y值
    train_y_tf = ss.fit_transform(np.asarray(train_y))
    train_y_tf = np.array(train_y_tf).astype(floatX)
    # NN参数设置
    learning_rate = 0.003
    IterationTime = 60000
    # NUM是总的参数个数？大于就行了
    NUM = (input_size + 1) * (20 + 1)
    Hidden = 4
    accuracy_train = [0, 0, 0]
    accuracy_test = [0, 0, 0]
    gen = 0

    notes.append('%s PCA_n is : %s ,Dataset size is %s  ' % (file_name, PCA_n, len(PCA_result)))
    # NN训练指标是精度全部达到98%以上且最多训练5代
    while ((accuracy_train[0] < 0.95 or accuracy_train[1] < 0.95 or accuracy_train[2] < 0.95 or
            accuracy_test[0] < 0.95 or accuracy_test[1] < 0.95 or accuracy_test[2] < 0.95) and gen < 5):
        # while ( gen < 5):
        # parameter initialization
        best_generation = ga_encoding(NUM)
        start_time = datetime.datetime.now()
        # BP
        w1, w2, b1, b2, accuracy_train, accuracy_test = bp_train(best_generation)
        # 这一步如果精度训练满足了就不需要再训练了，否则会从头开始训练
        gen += 1

        end_time = datetime.datetime.now()
        interval = (end_time - start_time).seconds
        final_time = interval / 60.0
        notes.append('gen is : %s , Spend time is %.2f  min' % (gen, final_time))
        print('final_time is %.2f ,  com_a is %s,  PCA_n is %s  ,gen is %s ' % (final_time, com_a, PCA_n, gen))
    print(len(w1),len(w2),b1,"heihei",b2)

    with open(notes_path, 'a', newline='') as writer:
        for row in notes:
            row = str(row)
            writer.write(row)
            writer.write('\n')
        writer.write('\n')
        writer.write('\n')
        writer.write('\n')
        writer.write('\n')

    # 获取归一化参数
    means = ss.mean_
    scales = ss.scale_
    # 将归一化参数保存到 txt 文件
    scaler_path = rf'/export01/jfzhu/Code/MultObjectRL/MORL_BP/morl/JuJuData/{file_name}/tf_model/{file_name}_scaler_info.txt'
    with open(scaler_path, "w") as file:
        file.write("Means: " + " ".join(map(str, means)) + "\n")
        file.write("Scales: " + " ".join(map(str, scales)) + "\n")
    print("归一化参数已保存至", scaler_path)
