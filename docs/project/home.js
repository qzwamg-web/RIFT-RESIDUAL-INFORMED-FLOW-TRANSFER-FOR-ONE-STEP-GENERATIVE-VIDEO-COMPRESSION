const $=id=>document.getElementById(id)
const scenes=[
  {
    "id": "bosphorus",
    "title": "Bosphorus",
    "detail": "Water & fine texture",
    "dataset": "UVG",
    "video": "Bosphorus_1920x1080_120fps_420_8bit_YUV",
    "frame": 66,
    "width": 1920,
    "height": 1080,
    "roi": [
      960,
      870,
      384,
      144
    ],
    "methods": {
      "original": {
        "label": "Original",
        "src": "media/bosphorus/original.webp",
        "bpp": null,
        "qp": null,
        "rate_kind": null
      },
      "glc": {
        "label": "GLC",
        "src": "media/bosphorus/glc.webp",
        "bpp": 0.005247898816185839,
        "qp": 0,
        "rate_kind": "official_entropy_estimate_not_bitstream"
      },
      "rift": {
        "label": "RIFT",
        "src": "media/bosphorus/rift.webp",
        "bpp": 0.005227162479575163,
        "qp": 63,
        "rate_kind": "actual_rANS_payload_bytes"
      }
    },
    "thumbnail": "media/bosphorus/thumb.webp"
  },
  {
    "id": "mcl12",
    "title": "City skyline",
    "detail": "Foliage & building edges",
    "dataset": "MCL-JCV",
    "video": "videoSRC12_1920x1080_30",
    "frame": 41,
    "width": 1920,
    "height": 1080,
    "roi": [
      1440,
      774,
      384,
      144
    ],
    "methods": {
      "original": {
        "label": "Original",
        "src": "media/mcl12/original.webp",
        "bpp": null,
        "qp": null,
        "rate_kind": null
      },
      "glc": {
        "label": "GLC",
        "src": "media/mcl12/glc.webp",
        "bpp": 0.005298709315460882,
        "qp": 0,
        "rate_kind": "official_entropy_estimate_not_bitstream"
      },
      "rift": {
        "label": "RIFT",
        "src": "media/mcl12/rift.webp",
        "bpp": 0.006354517718545752,
        "qp": 63,
        "rate_kind": "actual_rANS_payload_bytes"
      }
    },
    "thumbnail": "media/mcl12/thumb.webp"
  },
  {
    "id": "mcl03",
    "title": "Gilded interior",
    "detail": "Fine wall texture",
    "dataset": "MCL-JCV",
    "video": "videoSRC03_1920x1080_30fps",
    "frame": 89,
    "width": 1920,
    "height": 1080,
    "roi": [
      384,
      54,
      384,
      144
    ],
    "methods": {
      "original": {
        "label": "Original",
        "src": "media/mcl03/original.webp",
        "bpp": null,
        "qp": null,
        "rate_kind": null
      },
      "glc": {
        "label": "GLC",
        "src": "media/mcl03/glc.webp",
        "bpp": 0.004812382954154528,
        "qp": 0,
        "rate_kind": "official_entropy_estimate_not_bitstream"
      },
      "rift": {
        "label": "RIFT",
        "src": "media/mcl03/rift.webp",
        "bpp": 0.005649102902879902,
        "qp": 63,
        "rate_kind": "actual_rANS_payload_bytes"
      }
    },
    "thumbnail": "media/mcl03/thumb.webp"
  },
  {
    "id": "bqterrace",
    "title": "BQTerrace",
    "detail": "Railings & architectural detail",
    "dataset": "HEVC-B",
    "video": "BQTerrace_1920x1080_60fps",
    "frame": 0,
    "width": 1920,
    "height": 1080,
    "roi": [
      960,
      102,
      384,
      144
    ],
    "methods": {
      "original": {
        "label": "Original",
        "src": "media/bqterrace/original.webp",
        "bpp": null,
        "qp": null,
        "rate_kind": null
      },
      "glc": {
        "label": "GLC",
        "src": "media/bqterrace/glc.webp",
        "bpp": 0.007213825450029248,
        "qp": 0,
        "rate_kind": "official_entropy_estimate_not_bitstream"
      },
      "rift": {
        "label": "RIFT",
        "src": "media/bqterrace/rift.webp",
        "bpp": 0.005581325954861111,
        "qp": 63,
        "rate_kind": "actual_rANS_payload_bytes"
      }
    },
    "thumbnail": "media/bqterrace/thumb.webp"
  }
]
let current=scenes[0]
function show(s){
  current=s
  const left=$('mode').value
  for(const [id,key] of [['left',left],['right','rift']]){
    $(id).src='comparisons/'+s.methods[key].src
    $(id).alt=s.methods[key].label+' · '+s.title
  }
  $('before').textContent=s.methods[left].label
  $('scene').textContent=s.title
  $('info').textContent=s.dataset+' · Frame '+s.frame
  $('rate').textContent=left==='glc'?s.methods.glc.bpp.toFixed(5)+' bpp estimated':'Uncompressed reference'
  $('payload').textContent='RIFT · '+s.methods.rift.bpp.toFixed(5)+' bpp payload'
  $('full').href='comparisons/#'+s.id
  document.querySelectorAll('.thumbs button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===s.id))
}
const selectScene=()=>show(scenes.find(s=>s.id===location.hash.slice(1))||current)
window.addEventListener('hashchange',selectScene)
document.querySelectorAll('.thumbs button').forEach((b,i)=>b.onclick=()=>{
  history.replaceState(null,'','#'+scenes[i].id)
  show(scenes[i])
})
$('mode').onchange=()=>show(current)
$('split').oninput=()=> $('split').parentElement.style.setProperty('--pos',$('split').value+'%')
selectScene()
const findings=[
  $('finding').textContent,
  'On UVG, RIFT and GNVC-VD differ by only 0.0002 in LPIPS-VGG. RIFT has 0.0175 lower DISTS, while GNVC-VD gains 1.13 dB in PSNR.',
  'On MCL-JCV, RIFT improves PSNR by 1.91 dB and lowers warping error by 34.2% compared with GVC-RT. GVC1D has the lowest warping error.'
]
const notes=[
  $('plot-note').textContent,
  'Lower warping error indicates greater consistency across adjacent frames. GLC-Video and GVC1D use estimated rates.',
  'We resize the source to 1280 × 720 using bicubic interpolation with antialiasing. The last row compares patch FID.'
]
for(const id of ['arch','datasets','curves']){
  const buttons=$(id).querySelectorAll('button')
  buttons.forEach((button,index)=>button.onclick=()=>{
    buttons.forEach(b=>b.setAttribute('aria-pressed',b===button))
    if(id==='datasets'){
      for(const container of ['matched','tables']){
        $(container).querySelectorAll('table').forEach((t,i)=>t.hidden=i!==index)
      }
      $('finding').textContent=findings[index]
      return
    }
    const view=id==='arch'?document.querySelector('#method .diagram'):$('chart')
    view.href=view.firstElementChild.src=button.dataset.file
    view.firstElementChild.alt=button.textContent
    if(id==='curves')$('plot-note').textContent=notes[index]
  })
}
$('copy').onclick=async()=>{
 const block=document.querySelector('pre')
 try{await navigator.clipboard.writeText(block.textContent);$('copy').textContent='Copied'}
 catch{const selection=getSelection();selection.selectAllChildren(block);$('copy').textContent='Selected · copy manually'}
 setTimeout(()=>$('copy').textContent='Copy BibTeX',2400)
}
