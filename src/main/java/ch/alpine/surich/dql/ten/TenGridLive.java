// code by jph
package ch.alpine.surich.dql.ten;

import java.util.Random;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.surich.dql.LiveLearn;
import ch.alpine.surich.dql.LiveLearn.Simulate;
import ch.alpine.tensor.Tensor;

@ReflectionMarker
class TenGridLive extends TenGridBase {
  public final LiveLearn liveLearn = new LiveLearn();

  @Override
  NetLayer train() {
    NetModel netModel = tenGridParam.create();
    NetLayer netLayer = netModel.netLayer();
    final Random random = new Random(seed);
    NetLayers.initialize(netLayer, random);
    NetOptimizer netOptimizer = tenGridParam.netOptimizer(netLayer);
    Simulate simulate = liveLearn.new Simulate(tenGrid, netModel, netOptimizer);
    Tensor startStates = tenGrid.startStates();
    for (int ep = 1; ep <= tenGridParam.episodeCount; ++ep) {
      int start = random.nextInt(startStates.length());
      simulate.episode(startStates.ref(start), tenGridParam.p_explore, random);
    }
    return netLayer;
  }

  static void main() {
    new TenGridLive().runStandalone();
  }
}
