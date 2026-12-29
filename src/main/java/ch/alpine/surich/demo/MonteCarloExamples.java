// code by fluric
package ch.alpine.surich.demo;

import java.util.function.Supplier;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.surich.d.airport.Airport;
import ch.alpine.surich.d.cliff.Cliffwalk;
import ch.alpine.surich.d.gambler.GamblerModel;
import ch.alpine.surich.d.grid2.Ch04Gridworld;
import ch.alpine.surich.d.infvar.InfiniteVariance;
import ch.alpine.surich.d.maxbias.Maxbias;
import ch.alpine.surich.d.maze.DynamazeHelper;
import ch.alpine.surich.d.racetrack.RacetrackHelper;
import ch.alpine.surich.d.vs.VirtualStations;
import ch.alpine.surich.d.windy.Windygrid;
import ch.alpine.surich.d.wireloop.RewardFunc;
import ch.alpine.surich.d.wireloop.WireloopHelper;
import ch.alpine.surich.d.wireloop.Wireloops;
import ch.alpine.tensor.Rational;

public enum MonteCarloExamples implements Supplier<DiscreteModel> {
  AIRPORT(() -> Airport.INSTANCE), //
  VIRTUALSTATIONS(() -> VirtualStations.INSTANCE), //
  GAMBLER_20(() -> new GamblerModel(20, Rational.of(4, 10))), //
  GAMBLER_100(GamblerModel::createDefault), //
  MAZE2(() -> DynamazeHelper.original("maze2")), //
  MAZE5(() -> DynamazeHelper.create5(3)), //
  WIRELOOP_4(() -> {
    RewardFunc rewardInterface = Wireloops.freeSteps();
    rewardInterface = Wireloops.constantCost();
    return WireloopHelper.create("wire4", Wireloops::id_x, rewardInterface);
  }), //
  WIRELOOP_5(() -> {
    RewardFunc rewardInterface = Wireloops.freeSteps();
    rewardInterface = Wireloops.constantCost();
    return WireloopHelper.create("wire5", Wireloops::id_x, rewardInterface);
  }), //
  WIRELOOP_C(() -> {
    RewardFunc rewardInterface = Wireloops.freeSteps();
    rewardInterface = Wireloops.constantCost();
    return WireloopHelper.create("wirec", Wireloops::id_x, rewardInterface);
  }), //
  GRIDWORLD(Ch04Gridworld::new), //
  INFINITEVARIANCE(InfiniteVariance::new), //
  RACETRACK(() -> RacetrackHelper.create("track0", 5)), //
  CLIFFWALK(() -> new Cliffwalk(12, 4)), //
  MAXBIAS(() -> new Maxbias(5)), //
  WINDYGRID(Windygrid::createFour), //
  ;

  private final Supplier<DiscreteModel> supplier;

  MonteCarloExamples(Supplier<DiscreteModel> supplier) {
    this.supplier = supplier;
  }

  @Override
  public DiscreteModel get() {
    return supplier.get();
  }
}
