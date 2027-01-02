// code by fluric
package ch.alpine.surich.d.airport;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.pol.UcbPolicy;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.td.Sarsa;
import ch.alpine.subare.td.SarsaType;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.StateAction;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

class AirportTest {
  @Test
  void testTerminalState() {
    Airport airport = Airport.INSTANCE;
    assertTrue(airport.isTerminal(Tensors.vector(Airport.LASTT, 0, Airport.VEHICLES)));
    assertEquals(airport.actions(Tensors.vector(Airport.LASTT, 0, Airport.VEHICLES)), Tensors.empty());
    assertEquals(airport.expectedReward(Tensors.vector(Airport.LASTT, 0, Airport.VEHICLES), Tensors.of(RealScalar.ZERO), null), RealScalar.ZERO);
    assertEquals(airport.sampleReward(Tensors.vector(Airport.LASTT, 0, Airport.VEHICLES), Tensors.of(RealScalar.ZERO),
        Tensors.vector(Airport.LASTT, 0, Airport.VEHICLES)), RealScalar.ZERO);
  }

  @Test
  void testCustProb() {
    Airport airport = Airport.INSTANCE;
    Tensor state = Tensors.vector(1, 2, 3);
    Tensor actions = airport.actions(state);
    assertEquals(actions.length(), 12);
    int probes = 3000;
    Clip clip = Clips.absolute(2);
    for (Tensor action : actions) {
      Tensor next = airport.move(state, action);
      assertEquals(next.get(0), RealScalar.of(2));
      Scalar R = airport.expectedReward(state, action, next);
      Scalar total = IntStream.range(0, probes) //
          .mapToObj(_ -> airport.sampleReward(state, action, next)) //
          .reduce(Scalar::add).orElseThrow();
      Scalar mean = total.divide(DoubleScalar.of(probes));
      if (!clip.isInside(R.subtract(mean))) {
        System.err.println(state + " " + action);
        System.err.println(R + " " + mean);
        throw new Throw(state, action, R, mean);
        // fail(); // does not always work
      }
    }
  }

  @Test
  void testSimple() {
    Airport airport = Airport.INSTANCE;
    DiscreteQsa qsa = DiscreteQsa.build(airport);
    StateActionCounter sac = new DiscreteStateActionCounter();
    Sarsa sarsa = SarsaType.ORIGINAL.sarsa(ConstantLearningRate.of(RealScalar.ZERO), //
        qsa, sac, PolicyType.EGREEDY.bestEquiprobable(airport, qsa, sac));
    for (Tensor state : airport.allStates()) {
      for (Tensor action : airport.actions(state)) {
        assertFalse(sarsa.sac().isEncountered(StateAction.key(state, action)));
        assertEquals(sarsa.sac().stateActionCount(StateAction.key(state, action)), 0);
        assertEquals(sarsa.sac().stateCount(state), 0);
      }
    }
    Tensor state = airport.allStates().get(0);
    Tensor action = airport.actions(state).get(0);
    Tensor nextState = airport.move(state, action);
    sarsa.digest(new StepRecord(state, action, RealScalar.ZERO, nextState, false));
    for (Tensor s : airport.allStates()) {
      for (Tensor a : airport.actions(state)) {
        if (state.equals(s)) {
          assertEquals(sarsa.sac().stateCount(s), 1);
          if (action.equals(a)) {
            assertTrue(sarsa.sac().isEncountered(StateAction.key(s, a)));
            assertEquals(sarsa.sac().stateActionCount(StateAction.key(s, a)), 1);
          } else {
            assertEquals(sarsa.sac().stateActionCount(StateAction.key(s, a)), 0);
            assertFalse(sarsa.sac().isEncountered(StateAction.key(s, a)));
          }
        } else {
          assertEquals(sarsa.sac().stateCount(s), 0);
        }
      }
    }
  }

  public static DiscreteQsa getUcbInQsa(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    DiscreteQsa qsaWithUcb = DiscreteQsa.build(discreteModel);
    UcbPolicy ucbPolicy = new UcbPolicy(discreteModel, qsa, sac);
    for (Tensor state : discreteModel.allStates())
      for (Tensor action : discreteModel.actions(state))
        qsaWithUcb.assign(state, action, ucbPolicy.getUpperConfidenceBound(state, action));
    return qsaWithUcb;
  }

  @Test
  void testUcb() {
    Airport airport = Airport.INSTANCE;
    DiscreteQsa qsa = DiscreteQsa.build(airport);
    StateActionCounter sac = new DiscreteStateActionCounter();
    Sarsa sarsa = SarsaType.ORIGINAL.sarsa(ConstantLearningRate.of(RealScalar.ZERO), //
        qsa, sac, PolicyType.EGREEDY.bestEquiprobable(airport, qsa, sac));
    DiscreteQsa ucbInQsa = getUcbInQsa(airport, qsa, sarsa.sac());
    UcbPolicy ucbPolicy = new UcbPolicy(airport, qsa, sac);
    for (Tensor state : airport.allStates()) {
      for (Tensor action : airport.actions(state)) {
        assertEquals(ucbPolicy.getUpperConfidenceBound(state, action), DoubleScalar.POSITIVE_INFINITY);
        assertEquals(ucbInQsa.value(state, action), DoubleScalar.POSITIVE_INFINITY);
      }
    }
    Tensor state = airport.allStates().get(0);
    Tensor action = airport.actions(state).get(0);
    Tensor nextState = airport.move(state, action);
    sarsa.digest(new StepRecord(state, action, RealScalar.ZERO, nextState, false));
    ucbInQsa = getUcbInQsa(airport, qsa, sarsa.sac());
    for (Tensor s : airport.allStates()) {
      for (Tensor a : airport.actions(s)) {
        if (s.equals(state) && a.equals(action))
          assertEquals(ucbInQsa.value(s, a), RealScalar.ZERO);
        else
          assertEquals(ucbInQsa.value(s, a), DoubleScalar.POSITIVE_INFINITY);
      }
    }
  }
}
