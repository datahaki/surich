// code by jph
package ch.alpine.surich.net;

import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;

public record NetModelData(NetModel netModel, TrainingData trainingData) {
  public void init(RandomGenerator randomGenerator) {
    NetLayers.initialize(netModel.netLayer(), randomGenerator);
  }
}
