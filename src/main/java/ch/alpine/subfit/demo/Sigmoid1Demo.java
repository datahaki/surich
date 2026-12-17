// code by jph
package ch.alpine.subfit.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.stream.IntStream;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.DensityPlot;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.str.SingletonLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.api.ScalarBinaryOperator;
import ch.alpine.tensor.col.ColorDataGradients;
import ch.alpine.tensor.opt.nd.BoxRandomSample;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.pdf.RandomSample;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.BernoulliDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class Sigmoid1Demo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier {
    public static final Clip DOMAIN = Clips.absoluteOne();
    public Integer samples = 30;
    public final OptLinearChain optLinearChain = new OptLinearChain();

    @Override
    public NetTrainComponent get() {
      return new InnerComponent();
    }

    class InnerComponent extends NetTrainComponent {
      final CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
      final TrainingData trainingData;

      public InnerComponent() {
        super(seed);
        // assignment of random labels to points
        trainingData = new TrainingData( //
            RandomSample.of(new BoxRandomSample(cbb), randomGenerator, samples), //
            RandomVariate.of(BernoulliDistribution.of(0.5), randomGenerator, samples));
      }

      @Override
      public NetModelData createNetModelData() {
        NetLayer netLayer = optLinearChain.create(2, 1);
        NetModel netModel = NetModels.sigmoid( //
            netLayer, //
            SingletonLayer.VectorToScalar);
        return new NetModelData(netModel, () -> trainingData);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(1);
        Show show = new Show();
        ScalarBinaryOperator sbo = (x, y) -> (Scalar) netLayer.forward(Tensors.of(x, y));
        Clip clip = Clips.operator(RealScalar.of(1.2)::multiply).apply(DOMAIN);
        CoordinateBoundingBox cbb = CoordinateBoundingBox.of(clip, clip);
        show.add(DensityPlot.of(sbo, cbb, ColorDataGradients.COPPER));
        Tensor xdata = trainingData.xdata();
        Tensor ydata = trainingData.ydata();
        Tensor p0 = Tensor.of(IntStream.range(0, xdata.length()).filter(i -> Scalars.isZero(ydata.Get(i))).mapToObj(xdata::get));
        Tensor p1 = Tensor.of(IntStream.range(0, xdata.length()).filter(i -> !Scalars.isZero(ydata.Get(i))).mapToObj(xdata::get));
        show.add(ListPlot.of(p0));
        show.add(ListPlot.of(p1));
        show.render_autoIndent(graphics, list.get(0));
      };
    }
  }

  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new InnerComponentSupplier();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new Sigmoid1Demo().runStandalone();
  }
}
