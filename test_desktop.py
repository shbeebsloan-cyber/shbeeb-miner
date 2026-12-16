"""Exercise GUI and real workers with local synthetic work. No public requests."""
import os,sys,time,json,threading,tempfile,http.server
import engine
if sys.argv[1:2]==['--worker']:
    engine.POOL='http://127.0.0.1:'+os.environ['TEST_PORT']
    engine.worker(json.loads(sys.argv[2]),sys.argv[3],sys.argv[4])
    sys.exit()
os.environ['QT_QPA_PLATFORM']='offscreen'
import main
from PySide6.QtCore import QSettings
def test():
    # Construct a dummy checksummed address.
    alpha='qpzry9x8gf2tvdw0s3jn54khce6mua7l'
    c=1
    for x in [3,3,3,0,19,8,2]+[0]*39:
        t=c>>25
        c=(c&33554431)<<5^x
        for i,v in enumerate([0x3b6a57b2,0x26508e6d,0x1ea119fa,0x3d4233dd,0x2a1462b3]):
            if t>>i&1:c^=v
    addr='shb1'+'q'*33+''.join(alpha[((c^1)>>i)&31] for i in range(25,-1,-5))
    assert engine.valid(addr) and not engine.valid(addr[:-1]+'!')
    for n in ['3060 Ti','4090','4070 Ti SUPER','5090 Laptop GPU']:
        assert engine.eligible('NVIDIA GeForce RTX '+n)
    for n in ['NVIDIA GeForce RTX 2090','NVIDIA RTX 4000 Ada','Apple M4','AMD RX 5090','NVIDIA GeForce RTX 6090']:
        assert not engine.eligible(n)
    seen=set()
    class Pool(http.server.BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path=='/api/work':
                assert data['address']==addr
                seen.add((data['mode'],data['worker']))
                reply=dict(job='test',prefix='00'*76,share_target='001'+'f'*61)
            else:
                assert self.path=='/api/submit' and data['job']=='test'
                from shbeebhash import pow_hash
                header=bytes(76)+data['nonce'].to_bytes(4,'little')
                reply=dict(ok=int.from_bytes(pow_hash(header),'little')<2**245)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Pool)
    os.environ['TEST_PORT']=str(server.server_port)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    app=main.QApplication([])
    tmp=tempfile.TemporaryDirectory()
    main.QSettings=lambda *a:QSettings(tmp.name+'/test.ini',QSettings.IniFormat)
    original=main.command
    def command(proc,args):
        if args[0]=='--worker':
            proc.setProcessChannelMode(proc.ProcessChannelMode.MergedChannels)
            proc.start(sys.executable,[__file__]+args)
        else:original(proc,args)
    main.command=command
    w=main.Window()
    w.show()
    def until(fn):
        end=time.time()+75
        while not fn():
            app.processEvents()
            time.sleep(.03)
            assert time.time()<end,w.log.toPlainText()
    try:
        until(lambda:w.rows)
        assert not w.start.isEnabled()
        w.addr.setText(addr)
        for r in w.rows:r['switch'].setChecked(True)
        w.start.click()
        until(lambda:all(r['stats'].get('shares',0)>0 for r in w.rows))
        until(lambda:all('per share' in r['detail'].text() for r in w.rows))
        assert int(w.values[0].text().replace(',',''))>0 and w.values[1].text()=='0'
        print('Public',w.total.text(),seen,flush=True)
        assert len(seen)==len(w.rows)
        if len(w.rows)>1:
            w.rows[0]['switch'].click()
            assert not w.rows[0]['proc'] and w.active
        w.start.click()
        assert not w.active and not any(r['proc'] for r in w.rows)
        w.group.buttons()[1].click()
        w.start.click()
        until(lambda:any(r['stats'] for r in w.rows))
        assert any(mode=='solo' for mode,_ in seen)
        print('Solo OK',seen,flush=True)
    finally:
        w.close()
        server.shutdown()
    assert not any(r['proc'] for r in w.rows)
    print('PASS')
if __name__=='__main__':test()
