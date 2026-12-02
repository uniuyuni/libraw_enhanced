"""Display conversion must preserve in-gamut Lightroom luminance and colour."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from build_green_lightroom_viewer import gamut,encode


class LightroomDisplayTest(unittest.TestCase):
    def test_in_gamut_export_is_unchanged_before_gamma_encoding(self):
        rgb=np.array([[[.1,.3,.8],[.8,.4,.2],[0.,0.,0.],[1.,1.,1.]]])
        np.testing.assert_allclose(gamut(rgb),rgb,atol=1e-7)
        encoded=encode(rgb)
        self.assertEqual(encoded.dtype,np.uint8)
        np.testing.assert_array_equal(encoded[0,2],[0,0,0])
        np.testing.assert_array_equal(encoded[0,3],[255,255,255])

    def test_gamut_mapping_keeps_luminance_when_sdr_y_is_representable(self):
        rgb=np.array([[[-.1,.5,1.8],[1.4,.2,.1]]])
        result=gamut(rgb);y=np.array([.2126,.7152,.0722])
        self.assertTrue(((result>=0)&(result<=1)).all())
        np.testing.assert_allclose(result@y,rgb@y,atol=2e-7)


if __name__=='__main__':unittest.main()
