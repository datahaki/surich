// code by jph
package ch.alpine.surich.ch01.fwn;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.ConsoleGame;
import ch.alpine.tensor.sca.Chop;

enum FourWinsPlay {
  ;
  public static ConsoleGame perfect() {
    DiscreteModel discreteModel = new FourWins(4, 4);
    DiscreteQsa discreteQsa = ActionValueIteration.solve(discreteModel, Chop._03);
    StateActionCounter sac = new DiscreteStateActionCounter();
    Policy policy = PolicyType.GREEDY.bestEquiprobable(discreteModel, discreteQsa, sac);
    return new ConsoleGame(policy, FourWins::toString, discreteQsa);
  }

  static void main() {
    perfect().runStandalone();
  }
}
