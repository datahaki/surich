// code by jph
package ch.alpine.surich.dql.ten;

import java.util.Random;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.surich.dql.ReplayLearn;
import ch.alpine.surich.dql.ReplayLearn.Simulate;
import ch.alpine.tensor.Tensor;

@ReflectionMarker
class TenGridReplay extends TenGridBase {
  public Integer replayEvery = 5;
  public final ReplayLearn replayLearn = new ReplayLearn();

  @Override
  NetLayer train() {
    NetModel netModel = tenGridParam.create();
    NetLayer netLayer = netModel.netLayer();
    Random random = new Random(seed);
    NetLayers.initialize(netLayer, random);
    NetOptimizer netOptimizer = tenGridParam.netOptimizer(netLayer);
    Simulate simulate = replayLearn.new Simulate(tenGrid, netModel, netOptimizer);
    Tensor startStates = tenGrid.startStates();
    for (int ep = 1; ep <= tenGridParam.episodeCount; ++ep) {
      int start = random.nextInt(startStates.length());
      simulate.episode(startStates.ref(start), tenGridParam.p_explore, random);
      if (ep % replayEvery == 0)
        simulate.replay(2, random);
    }
    return netLayer;
  }

  static void main() {
    new TenGridReplay().runStandalone();
  }
}
