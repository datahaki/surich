// code by jph
package ch.alpine.subfit.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.DensityPlot;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.fig.plt.PolygonPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.lin.SwiGLULayer;
import ch.alpine.subnet.lay.str.SingletonLayer;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.reg.NetRegularizations;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.api.ScalarBinaryOperator;
import ch.alpine.tensor.col.ColorDataGradients;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;
import ch.alpine.tensor.sca.AbsSquared;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.tri.Sin;

@ReflectionMarker
class SwiGLUInterp2Demo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier {
    public static final Clip DOMAIN = Clips.absolute(1);
    public Integer samples = 100;
    public Integer hidden = 5;
    public Scalar l2 = RealScalar.of(0.001);

    @Override
    public NetTrainComponent get() {
      return new InnerComponent();
    }

    private static Scalar truth(Tensor x) {
      return Sin.FUNCTION.apply(x.Get(0)).multiply(x.Get(1));
    }

    class InnerComponent extends NetTrainComponent {
      final TrainingData trainingData;

      public InnerComponent() {
        super(seed);
        Distribution dist = UniformDistribution.of(DOMAIN);
        Tensor X = RandomVariate.of(dist, randomGenerator, samples, 2);
        Tensor Y = TensorMap.of(x -> truth(x), X);
        trainingData = new TrainingData(X, Y);
      }

      @Override
      public NetModelData createNetModelData() {
        SwiGLULayer swiGLULayer = new SwiGLULayer(2, hidden, 1);
        swiGLULayer.setRegularization(NetRegularizations.l2(l2));
        NetModel netModel = new NetModel(NetChain.join( //
            swiGLULayer, //
            SingletonLayer.VectorToScalar), //
            SquaredErrorLoss.INSTANCE);
        return new NetModelData(netModel, () -> trainingData);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
        Clip clip = Clips.operator(RealScalar.of(1.2)::multiply).apply(DOMAIN);
        CoordinateBoundingBox ext = CoordinateBoundingBox.of(clip, clip);
        ColorDataGradients cdg = ColorDataGradients.COPPER;
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(2);
        {
          Show show = new Show("function");
          ScalarBinaryOperator sbo = (x, y) -> truth(Tensors.of(x, y));
          show.add(DensityPlot.of(sbo, ext, cdg));
          show.add(PolygonPlot.of(cbb));
          show.add(ListPlot.of(trainingData.xdata()));
          show.render_autoIndent(graphics, list.get(0));
        }
        {
          Show show = new Show("squared residual");
          ScalarBinaryOperator sbo = (x, y) -> {
            Tensor p = Tensor.wrap(List.of(x, y));
            return AbsSquared.between((Scalar) netLayer.forward(p), truth(p));
          };
          show.add(DensityPlot.of(sbo, ext, cdg));
          // show.add(PolygonPlot.of(cbb));
          // show.add(ListPlot.of(trainingData.xdata()));
          show.render_autoIndent(graphics, list.get(1));
        }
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
    new SwiGLUInterp2Demo().runStandalone();
  }
}
