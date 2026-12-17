package ch.alpine.subfit.mus;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.alg.Dimensions;

class PiecePartDataCreatorTest {
  @Test
  void test() {
    PiecePartDataCreator piecePartDataCreator = new PiecePartDataCreator();
    TrainingData trainingData = piecePartDataCreator.createTrainingData(new Random(42));
    List<Integer> xdims = Dimensions.of(trainingData.xdata());
    IO.println(xdims);
    List<Integer> ydims = Dimensions.of(trainingData.ydata());
    IO.println(ydims);
  }
}
