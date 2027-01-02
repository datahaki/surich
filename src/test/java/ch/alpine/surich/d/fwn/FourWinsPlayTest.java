// code by jph
package ch.alpine.surich.d.fwn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.Sign;

class FourWinsPlayTest {
  @Test
  void test() {
    FourWins fourWins = new FourWins(4, 4);
    {
      Tensor state = Tensors.fromString("{{0,0,0,0},{1,1,1,1},{0,0,0,0},{0,0,0,0}}");
      Scalar reward = fourWins.reward(state);
      assertEquals(reward, RealScalar.NEGATIVE_ONE);
    }
    {
      Tensor state = Transpose.of(Tensors.fromString("{{0,0,0,0},{1,1,1,1},{0,0,0,0},{0,0,0,0}}"));
      Scalar reward = fourWins.reward(state);
      assertEquals(reward, RealScalar.NEGATIVE_ONE);
    }
  }

  @Test
  void testTerminal() {
    Random random = new Random(3);
    FourWins fourWins = new FourWins(4, 4);
    Distribution distribution = UniformDistribution.of(Clips.absoluteOne());
    for (int i = 0; i < 1000; ++i) {
      // IO.println(i);
      Tensor state = RandomVariate.of(distribution, random, 4, 4).maps(Sign.FUNCTION);
      boolean terminal = fourWins.isTerminal(state);
      // if (!terminal)
      // IO.println(FourWins.toString(state));
      assertTrue(terminal);
    }
  }
}
