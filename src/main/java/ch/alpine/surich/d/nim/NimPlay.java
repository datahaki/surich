// code by jph
package ch.alpine.surich.d.nim;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.ConsoleGame;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.sca.Chop;

enum NimPlay {
  ;
  public static ConsoleGame perfect() {
    Tensor start = Tensors.vector(1, 2, 3, 4, 4);
    DiscreteModel discreteModel = new NimModel(start);
    DiscreteQsa discreteQsa = ActionValueIteration.solve(discreteModel, Chop._03);
    StateActionCounter sac = new DiscreteStateActionCounter();
    Policy policy = PolicyType.GREEDY.bestEquiprobable(discreteModel, discreteQsa, sac);
    return new ConsoleGame(policy, NimModel::toString, discreteQsa);
  }

  static void main() {
    perfect().runStandalone();
  }
}
