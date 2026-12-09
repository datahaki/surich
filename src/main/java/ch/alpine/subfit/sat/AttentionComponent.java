// code by jph
package ch.alpine.subfit.sat;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

import ch.alpine.bridge.awt.VerticalTextDrawer;
import ch.alpine.bridge.fig.GraphicsGrid;
import ch.alpine.bridge.lang.UnicodeString;
import ch.alpine.bridge.math.SI;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorSum;
import ch.alpine.tensor.red.KroneckerDelta;
import ch.alpine.tensor.sca.Round;

public abstract class AttentionComponent extends NetTrainComponent implements Supplier<TrainingData> {
  private static final int EXAMPLES_SIZE = 15;
  // ---
  final TrainingDataCreator trainingDataCreator;
  public final TrainingData validateData;

  public AttentionComponent(int seed, TrainingDataCreator trainingDataCreator) {
    super(seed);
    this.trainingDataCreator = trainingDataCreator;
    validateData = get();
  }

  @Override
  public final TrainingData get() {
    return trainingDataCreator.createTrainingData(randomGenerator);
  }

  @Override
  protected final void paintComponent(Graphics graphics, NetModel netModel) {
    NetLayer netLayer = netModel.netLayer();
    List<Rectangle> list = GraphicsGrid.row(3, rectangles(1).get(0));
    {
      Tensor xdata = validateData.xdata();
      Tensor ydata = validateData.ydata();
      List<String> text = new ArrayList<>();
      text.add("Training Data Examples:");
      for (int c = 0; c < Math.min(EXAMPLES_SIZE, xdata.length()); ++c)
        text.add(xdata.ref(c) + " \u2192 " + ydata.ref(c));
      VerticalTextDrawer.draw(graphics, text, list.get(0), 14);
    }
    {
      List<String> text = new ArrayList<>();
      text.add("Network Accuracy:");
      // text.add("training: " + eval(netLayer, trainingData));
      text.add("validate: " + eval(netLayer, validateData));
      VerticalTextDrawer.draw(graphics, text, list.get(1), 14);
    }
  };

  private static String eval(NetLayer netLayer, TrainingData trainingData) {
    Tensor xdata = trainingData.xdata();
    Tensor ydata = trainingData.ydata();
    Scalar sum2 = (Scalar) TensorSum.sum(KroneckerDelta::of, netLayer.forwardBatch(xdata), ydata);
    return UnicodeString.of(Round._1.apply(SI.PERCENT.unitConvert(sum2.divide(RealScalar.of(ydata.length())))));
  }
}
