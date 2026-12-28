// code by jph
package ch.alpine.surich.dql.tic;

import java.util.Random;
import java.util.Scanner;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.sca.Chop;

enum TicTacToePlay {
  INSTANCE;

  private final TicTacToe ticTacToe = new TicTacToe();
  private final DiscreteQsa optionalQsa = ActionValueIteration.solve(ticTacToe, Chop._03);

  public void runStandalone() {
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policyType = PolicyType.GREEDY.bestEquiprobable(ticTacToe, optionalQsa, sac);
    Tensor state = ticTacToe.startStates().get(0);
    Random random = new Random();
    try (Scanner scanner = new Scanner(System.in)) {
      while (true) {
        {
          // IO.println(TicTacToe.toString(state));
          // computer makes move
          {
            Tensor actions = ticTacToe.actions(state);
            for (Tensor action : actions) {
              Scalar value = optionalQsa.value(state, action);
              IO.println("Qs(" + action + ") = " + value);
            }
          }
          Tensor actions = policyType.getBestActions(state);
          IO.println("best actions " + actions);
          if (Tensors.isEmpty(actions))
            break;
          Tensor action = actions.get(random.nextInt(actions.length()));
          IO.println("computer chooses " + action);
          StepRecord stepRecord = ticTacToe.sample(state, action);
          state = stepRecord.nextState();
          if (stepRecord.isTerminal()) {
            IO.println("computer wins !");
            break;
          }
        }
        {
          IO.println(TicTacToe.toString(state));
          Tensor actions = ticTacToe.actions(state);
          System.out.println("Please enter an integer : " + actions);
          int intValue = scanner.nextInt();
          Tensor action = RealScalar.of(intValue);
          StepRecord stepRecord = ticTacToe.sample(state, action);
          state = stepRecord.nextState();
          if (stepRecord.isTerminal()) {
            IO.println("you win !");
            break;
          }
        }
      }
    }
    IO.println(TicTacToe.toString(state));
  }

  static void main() {
    INSTANCE.runStandalone();
  }
}
