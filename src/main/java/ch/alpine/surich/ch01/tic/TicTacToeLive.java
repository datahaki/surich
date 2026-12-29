// code by jph
package ch.alpine.surich.ch01.tic;

import java.util.Random;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.Fuse;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.surich.dql.ReplayLearn;
import ch.alpine.surich.dql.ReplayLearn.Simulate;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.DecimalForm;

@ReflectionMarker
class TicTacToeLive extends ShowManipulate {
  private final TicTacToe ticTacToe = new TicTacToe();
  public final TicTacToeParam ticTacToeParam = new TicTacToeParam();
  public final ReplayLearn replayLearn = new ReplayLearn();
  public Integer seed = 0;
  public Integer replayEvery = 5;
  public transient Fuse redo = Fuse.init();

  @Override
  protected Show getShow() {
    NetModel netModel = ticTacToeParam.create();
    NetLayer netLayer = netModel.netLayer();
    Random random = new Random(seed);
    NetLayers.initialize(netLayer, random);
    NetOptimizer netOptimizer = ticTacToeParam.netOptimizer(netLayer);
    Simulate simulate = replayLearn.new Simulate(ticTacToe, netModel, netOptimizer);
    Tensor startStates = ticTacToe.startStates();
    for (int ep = 1; ep <= ticTacToeParam.episodeCount; ++ep) {
      int start = random.nextInt(startStates.length());
      simulate.episode(startStates.ref(start), ticTacToeParam.p_explore, random);
      if (ep % replayEvery == 0)
        simulate.replay(9, random);
    }
    Tensor forward = netLayer.forward(startStates.ref(0));
    IO.println(forward.maps(DecimalForm._3));
    Show show = new Show();
    return show;
  }

  static void main() {
    new TicTacToeLive().runStandalone();
  }
}
