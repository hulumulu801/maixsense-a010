import struct
import unittest
import numpy as np
from protocol import FrameParser, decode_mm
from processing import detect_regions, filter_depth
from visualization import render


def packet(raw, fid=1, tail=0xdd):
    h=bytearray(20)
    h[:2]=b'\x00\xff'
    struct.pack_into('<H',h,2,16+raw.size)
    h[14:16]=bytes(raw.shape)
    struct.pack_into('<H',h,16,fid)
    data=bytes(h)+raw.tobytes()
    return data+bytes((sum(data)&255,tail))

class ProtocolTests(unittest.TestCase):
    def test_fragmentation_and_multiple_frames(self):
        raw=np.arange(2500,dtype=np.uint8).reshape(50,50)
        wire=b'OK\r\n'+packet(raw,65535)+packet(raw,0,0xcc)
        p=FrameParser(); frames=[]
        for i in range(0,len(wire),37): frames.extend(p.feed(wire[i:i+37]))
        self.assertEqual([f.id for f in frames],[65535,0])
        np.testing.assert_array_equal(frames[0].raw,raw)
        self.assertFalse(p.buffer)
    def test_recovery(self):
        raw=np.full((25,25),80,np.uint8)
        corrupt=bytearray(packet(raw)); corrupt[-2]^=1
        p=FrameParser()
        frames=p.feed(b'\x00\xff\xff\xff'+corrupt+packet(raw,2))
        self.assertEqual([f.id for f in frames],[2]); self.assertGreaterEqual(p.bad,2)
    def test_full_frame(self):
        raw=np.full((100,100),140,np.uint8)
        frames=FrameParser().feed(packet(raw))
        self.assertEqual(frames[0].raw.shape,(100,100))
    def test_decode(self):
        raw=np.array([[0,51,102,255]],np.uint8)
        np.testing.assert_allclose(decode_mm(raw),[[np.nan,100,400,np.nan]],rtol=1e-6)
        np.testing.assert_allclose(decode_mm(raw,3,False),[[np.nan,153,306,765]])

class ProcessingTests(unittest.TestCase):
    def test_two_objects_and_background(self):
        d=np.full((100,100),1800.,np.float32)
        d[10:30,10:30]=450; d[50:80,60:90]=750
        d[5,5]=110; d[12,12]=np.nan
        f=filter_depth(d)
        self.assertTrue(np.isnan(f[12,12])); self.assertEqual(f[5,5],1800)
        regions=detect_regions(f,max_mm=1000)
        self.assertEqual([r.near for r in regions],[450,750])
        self.assertTrue(all(r.area>300 for r in regions))
    def test_touching_different_depth(self):
        d=np.full((25,25),np.nan,np.float32); d[:,:12]=400; d[:,12:]=900
        self.assertEqual([r.near for r in detect_regions(d)],[400,900])
    def test_invalid_and_render(self):
        raw=np.zeros((25,25),np.uint8); d=filter_depth(decode_mm(raw))
        self.assertEqual(detect_regions(d),[])
        self.assertEqual([i.size for i in render(d,raw,[],100,2000)],[(474,400),(400,400),(400,400)])

if __name__=='__main__': unittest.main()
