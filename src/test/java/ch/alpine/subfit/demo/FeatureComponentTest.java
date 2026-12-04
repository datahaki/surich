// code by jph
package ch.alpine.subfit.demo;

import org.junit.jupiter.api.Test;

import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;

class FeatureComponentTest {
  @Test
  void test() {
    FeatureComponent featureComponent = new FeatureComponent();
    NetTrainComponent netTrainComponent = featureComponent.get();
    NetModelData netTrainDataBatch = netTrainComponent.createNetModelDataBatch();
    // NetTrain netTrain = netTrainDataBatch.netTrain();
    // NetLayers.parametersAsMatrix(netTrain.netLayer());
  }
}
