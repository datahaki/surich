// code by jph
package ch.alpine.subfit;

import java.util.function.Supplier;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;

public record NetModelData(NetModel netModel, Supplier<TrainingData> supplier_trainingData) {
  public void init(RandomGenerator randomGenerator) {
    NetLayers.initialize(netModel.netLayer(), randomGenerator);
  }

  public void init() {
    NetLayers.initialize(netModel.netLayer());
  }
}
