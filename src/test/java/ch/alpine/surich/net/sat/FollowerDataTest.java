// code by jph
package ch.alpine.surich.net.sat;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.alg.Partition;
import ch.alpine.tensor.red.Tally;

class FollowerDataTest {
  @Test
  void test() {
    Random random = new Random();
    int l = 8;
    int samples = 20;
    FollowerData synData = new FollowerData(l, 10);
    TrainingData trainingData = synData.next(random, samples);
    assertEquals(trainingData.xdata().get(0).length(), l);
    for (int i = 0; i < samples; ++i) {
      String string = trainingData.xdata().get(i) + " -> " + trainingData.ydata().get(i);
      IO.println(string);
    }
  }

  @Test
  void testMore() {
    Random random = new Random(42);
    int l = 8;
    int samples = 20;
    FollowerData synData = new FollowerData(l, 10);
    TrainingData trainingData = synData.next(random, samples);
    assertEquals(trainingData.xdata().length(), samples);
    assertEquals(trainingData.ydata().length(), samples);
    for (int i = 0; i < samples; ++i) {
      Tensor x = trainingData.xdata().get(i);
      Tensor y = trainingData.ydata().get(i);
      Map<Tensor, Long> map = Tally.of(x);
      long lng = map.get(Last.of(x));
      assertEquals(lng, 2);
      Tensor part = Partition.of(x, 2, 1);
      Map<Tensor, Long> map2 = Tally.of(part);
      long sup = map2.get(Tensors.of(Last.of(x), y));
      assertEquals(sup, 1);
    }
  }
}
