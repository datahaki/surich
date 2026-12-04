// code by jph
package ch.alpine.surich.net.sat;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.Tensor;

class SynDataTest {
  @Test
  void test() {
    Random random = new Random();
    int l = 8;
    SynData synData = new SynData(l, 10);
    Tensor next = synData.next(random);
    assertEquals(next.get(0).length(), l);
    // Tensor last = Last.of(next.get(0));
    // int res = next.Get(1).number().intValue();
  }
}
