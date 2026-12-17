// code by jph
package ch.alpine.subfit.sat;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.OptParam;
import ch.alpine.subfit.sat.AttentionDemo.AttentionComponent;
import ch.alpine.subfit.sat.AttentionDemo.AttentionComponent.Mode;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.run.NetTrain;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Mean;

class AttentionDemoTest {
  @ParameterizedTest
  @EnumSource
  void test(Mode mode) {
    AttentionDemo attentionDemo = new AttentionDemo();
    AttentionComponent ropeComponent = (AttentionComponent) attentionDemo.supplier();
    ropeComponent.mode = mode;
    ropeComponent.optTask.attentionTask = AttentionTask.MAXIMUM;
    ropeComponent.optTask.samples = 1000;
    ropeComponent.optTask.length = 6;
    ropeComponent.optTask.v = 4;
    NetTrainComponent netTrainComponent = ropeComponent.get();
    NetModelData netModelData = netTrainComponent.createNetModelData();
    OptParam optParam = attentionDemo.optParam;
    NetTrain netTrain = new NetTrain(netModelData.netModel(), optParam.create());
    netTrain.setMaxEpochs(10);
    netModelData.init();
    netTrain.runAsBatches(netModelData.supplier_trainingData(), 100);
    NetLayer netLayer = netModelData.netModel().netLayer();
    TrainingData trainingData = netModelData.supplier_trainingData().get();
    Tensor X = trainingData.xdata();
    Tensor Y = trainingData.ydata();
    Tensor P = netLayer.forwardBatch(X);
    Scalar score = Mean.ofVector(Entrywise.eq().apply(P, Y));
    IO.println(score);
    assertTrue(Scalars.lessThan(Rational.HALF, score));
  }
}
