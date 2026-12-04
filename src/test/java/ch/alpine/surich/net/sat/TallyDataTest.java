// code by jph
package ch.alpine.surich.net.sat;

import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.run.TrainingData;

class TallyDataTest {
  @Test
  void test() {
    Random random = new Random(42);
    int samples = 10;
    TrainingData trainingData = new TallyData(8, 4).next(random, samples);
    for (int i = 0; i < samples; ++i) {
      String string = trainingData.xdata().get(i) + " -> " + trainingData.ydata().get(i);
      IO.println(string);
    }
  }
}
