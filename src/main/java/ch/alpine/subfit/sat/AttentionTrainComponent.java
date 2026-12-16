// code by jph
package ch.alpine.subfit.sat;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

import ch.alpine.bridge.awt.VerticalTextDrawer;
import ch.alpine.bridge.fig.GraphicsGrid;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.NetTrain;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorSum;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.io.TableBuilder;
import ch.alpine.tensor.red.KroneckerDelta;

public abstract class AttentionTrainComponent extends NetTrainComponent implements Supplier<TrainingData> {
  private static final int EXAMPLES_SIZE = 15;
  // ---
  final TrainingDataCreator trainingDataCreator;
  public final TrainingData validateData;
  private final TableBuilder tableBuilder = new TableBuilder();

  public AttentionTrainComponent(int seed, TrainingDataCreator trainingDataCreator) {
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
    Tensor points = tableBuilder.getColumns(0, 1);
    if (!Tensors.isEmpty(points)) {
      String string = Last.of(points).Get(1).maps(DecimalForm._1).toString();
      Show show = new Show("Network accuracy validation: " + string);
      show.add(ListLinePlot.of(points));
      show.render_autoIndent(graphics, list.get(1));
    }
  };

  @Override
  public boolean epoch(NetTrain netTrain) {
    NetLayer netLayer = netTrain.netModel().netLayer();
    Scalar eval = eval(netLayer, validateData);
    tableBuilder.appendRow(RealScalar.of(netTrain.getTotalEpochs()), SI.PERCENT.unitConvert(eval));
    return true;
  }

  private static Scalar eval(NetLayer netLayer, TrainingData trainingData) {
    Tensor xdata = trainingData.xdata();
    Tensor ydata = trainingData.ydata();
    Scalar sum2 = (Scalar) TensorSum.sum(KroneckerDelta::of, netLayer.forwardBatch(xdata), ydata);
    return sum2.divide(RealScalar.of(ydata.length()));
  }
}
