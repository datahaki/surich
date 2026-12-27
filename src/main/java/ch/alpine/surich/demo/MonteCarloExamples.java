// code by fluric
package ch.alpine.surich.demo;

import java.util.function.Supplier;

import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.mod.RewardInterface;
import ch.alpine.surich.airport.Airport;
import ch.alpine.surich.ch04.gambler.GamblerModel;
import ch.alpine.surich.ch04.grid.Ch04Gridworld;
import ch.alpine.surich.ch05.infvar.InfiniteVariance;
import ch.alpine.surich.ch05.racetrack.RacetrackHelper;
import ch.alpine.surich.ch05.wireloop.WireloopHelper;
import ch.alpine.surich.ch05.wireloop.Wireloops;
import ch.alpine.surich.ch06.cliff.Cliffwalk;
import ch.alpine.surich.ch06.maxbias.Maxbias;
import ch.alpine.surich.ch06.windy.Windygrid;
import ch.alpine.surich.ch08.maze.DynamazeHelper;
import ch.alpine.surich.virtualstations.VirtualStations;
import ch.alpine.tensor.Rational;

public enum MonteCarloExamples implements Supplier<MonteCarloInterface> {
  AIRPORT(() -> Airport.INSTANCE), //
  VIRTUALSTATIONS(() -> VirtualStations.INSTANCE), //
  GAMBLER_20(() -> new GamblerModel(20, Rational.of(4, 10))), //
  GAMBLER_100(GamblerModel::createDefault), //
  MAZE2(() -> DynamazeHelper.original("maze2")), //
  MAZE5(() -> DynamazeHelper.create5(3)), //
  WIRELOOP_4(() -> {
    RewardInterface wireloopReward = Wireloops.freeSteps();
    wireloopReward = Wireloops.constantCost();
    return WireloopHelper.create("wire4", Wireloops::id_x, wireloopReward);
  }), //
  WIRELOOP_5(() -> {
    RewardInterface wireloopReward = Wireloops.freeSteps();
    wireloopReward = Wireloops.constantCost();
    return WireloopHelper.create("wire5", Wireloops::id_x, wireloopReward);
  }), //
  WIRELOOP_C(() -> {
    RewardInterface wireloopReward = Wireloops.freeSteps();
    wireloopReward = Wireloops.constantCost();
    return WireloopHelper.create("wirec", Wireloops::id_x, wireloopReward);
  }), //
  GRIDWORLD(Ch04Gridworld::new), //
  INFINITEVARIANCE(InfiniteVariance::new), //
  RACETRACK(() -> RacetrackHelper.create("track0", 5)), //
  CLIFFWALK(() -> new Cliffwalk(12, 4)), //
  MAXBIAS(() -> new Maxbias(5)), //
  WINDYGRID(Windygrid::createFour), //
  ;

  private final Supplier<MonteCarloInterface> supplier;

  MonteCarloExamples(Supplier<MonteCarloInterface> supplier) {
    this.supplier = supplier;
  }

  @Override
  public MonteCarloInterface get() {
    return supplier.get();
  }
}
