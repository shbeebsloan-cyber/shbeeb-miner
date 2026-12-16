"""Verify routing with two identical RTX cards and mixed GPU vendors."""
from unittest.mock import patch, Mock
import engine

def test():
    import cuda_driver
    names=['NVIDIA GeForce RTX 4090','NVIDIA GeForce RTX 4090','NVIDIA GeForce RTX 2080']
    cards=[Mock(vendor='NVIDIA') for _ in names]
    for card,name in zip(cards,names):card.name=name
    amd=Mock(vendor='AMD')
    amd.name='Radeon'
    cl=Mock()
    platform=Mock()
    platform.get_devices.return_value=cards+[amd]
    cl.get_platforms.return_value=[platform]
    with patch.dict('sys.modules',pyopencl=cl),patch.object(cuda_driver,'cards',return_value=names):
        devices=engine.discover()
    assert [(d['backend'],d['index']) for d in devices[:4]]==[('super',0),('super',1),('opencl',2),('opencl',3)]
    assert devices[4]['backend']=='cpu'
    print('PASS mixed GPU routing')
if __name__=='__main__':test()
