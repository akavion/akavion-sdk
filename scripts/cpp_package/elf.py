"""Repair only the developer RPATH of an owned Linux x86_64 CMake module.

No general ELF rewriting: preserve every byte outside the existing RPATH slot.
The installed wheel relies on the tested system libstdc++ ABI floor, never the
build machine's compiler directory. Source modules remain unchanged.
"""
import struct


def runtime_path(raw, expected):
    data=bytearray(raw)
    if len(data)<64 or data[:7]!=b'\x7fELF\x02\x01\x01':
        raise ValueError('expected ELF64 little-endian module')
    if struct.unpack_from('<HH',data,16)!=(3,62):
        raise ValueError('expected Linux x86_64 shared module')
    phoff=struct.unpack_from('<Q',data,32)[0]
    phsize,phnum=struct.unpack_from('<HH',data,54)
    if phsize!=56 or not 1<=phnum<=128 or phoff+phnum*phsize>len(data):
        raise ValueError('invalid program headers')
    loads=[];dynamic=None
    for i in range(phnum):
        kind,_,offset,vaddr,_,filesz,_,_=struct.unpack_from('<IIQQQQQQ',data,phoff+i*phsize)
        if offset+filesz>len(data):raise ValueError('invalid segment bounds')
        if kind==1:loads.append((vaddr,offset,filesz))
        if kind==2:
            if dynamic is not None or filesz%16:raise ValueError('invalid dynamic segment')
            dynamic=(offset,filesz)
    if dynamic is None:raise ValueError('missing dynamic segment')
    entries=[]
    for offset in range(dynamic[0],sum(dynamic),16):
        tag,value=struct.unpack_from('<qQ',data,offset)
        if tag==0:break
        entries.append((tag,value))
    else:raise ValueError('unterminated dynamic segment')
    values={}
    for tag,value in entries:
        if tag in (5,10,15,29):
            if tag in values:raise ValueError('duplicate dynamic metadata')
            values[tag]=value
    paths=[value for tag,value in entries if tag in (15,29)]
    if len(paths)!=1 or 5 not in values or 10 not in values:raise ValueError('unexpected runtime path metadata')
    mapped=[off+values[5]-addr for addr,off,size in loads if addr<=values[5] and values[5]+values[10]<=addr+size]
    if len(mapped)!=1 or paths[0]>=values[10]:raise ValueError('invalid string table')
    start=mapped[0]+paths[0]
    end=data.find(b'\0',start,mapped[0]+values[10])
    if end<0:raise ValueError('unterminated runtime path')
    old=bytes(data[start:end]).decode('utf-8','strict')
    if old!=expected:raise ValueError('unreviewed build runtime path')
    new=b'$ORIGIN'
    if len(new)>end-start:raise ValueError('runtime path slot too small')
    if any(paths[0]<=value<=paths[0]+end-start for tag,value in entries if tag in (1,14)):
        raise ValueError('overlapping dependency string')
    data[start:end]=new+b'\0'*(end-start-len(new))
    assert data[:start]==raw[:start] and data[end:]==raw[end:]
    return bytes(data),dict(offset=start,slot_bytes=end-start,previous=old,current=new.decode())
