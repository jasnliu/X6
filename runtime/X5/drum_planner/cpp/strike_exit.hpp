// Narrow contact-exit proof for an interrupted generated percussion stroke.
// No world cells are removed. The unchanged padded stick is checked against
// every potentially overlapping occupied cell. Only initially touched connected
// surface components may be touched; their maximum AND summed penetrations
// must not increase. A conservative capsule
// is used ONLY for broad-phase rejection, never to waive an actual collision. All other full-body,
// self, zone and joint checks retain the ordinary PlanningScene policy.
#include <fcl/geometry/shape/cylinder.h>
#include <fcl/geometry/shape/box.h>
#include <fcl/narrowphase/collision.h>
struct ExitCell { Eigen::Vector3d low, high; double initial, previous; };

double segmentBoxDistance(const Eigen::Vector3d& a,const Eigen::Vector3d& b,
                          const Eigen::Vector3d& low,const Eigen::Vector3d& high) {
  Eigen::Vector3d d=b-a;
  std::vector<double> cuts{0.,1.};
  for(int j=0;j<3;j++) if(std::abs(d[j])>1e-15) for(double face:{low[j],high[j]}) {
    double t=(face-a[j])/d[j];if(t>0. && t<1.)cuts.push_back(t);
  }
  std::sort(cuts.begin(),cuts.end());
  auto squared=[&](double t) {
    auto p=(a+t*d).eval();double v=0.;
    for(int j=0;j<3;j++)v+=std::pow(std::max({low[j]-p[j],0.,p[j]-high[j]}),2);
    return v;
  };
  double best=std::min(squared(0.),squared(1.));
  for(size_t i=1;i<cuts.size();i++) {
    double mid=(cuts[i-1]+cuts[i])*.5,aa=0.,ab=0.;
    for(int j=0;j<3;j++) {
      double p=a[j]+mid*d[j];
      if(p<low[j] || p>high[j]) {double v=a[j]-(p<low[j]?low[j]:high[j]);aa+=d[j]*d[j];ab+=v*d[j];}
    }
    double t=aa>0.?std::clamp(-ab/aa,cuts[i-1],cuts[i]):mid;
    best=std::min({best,squared(cuts[i-1]),squared(cuts[i]),squared(t)});
  }
  return std::sqrt(best);
}

Json::Value checkStrikeExit(Checker& c,const Json::Value& r) {
  const auto& values=r["check_states"];
  if(!values.isArray() || values.size()<2 || values.size()>20000)
    throw std::runtime_error("Strike exit needs 2-20000 checked states");
  int joint=c.moving_side=="right"?6:5;
  double sign=c.moving_side=="right"?1.:-1.;
  Q start=vector7(values[0]),goal=vector7(values[values.size()-1]);
  if(start!=vector7(r["start"]) || goal!=vector7(r["goal"]))
    throw std::runtime_error("Strike exit endpoint mismatch");
  if(sign*(goal[joint]-start[joint])<=0. || std::abs(goal[joint]-start[joint])>14.*M_PI/180.)
    throw std::runtime_error("Strike exit must withdraw only J7/J6 toward prime within existing stroke limits");
  auto link=c.model->getLinkModel(c.stick_link);
  if(!link || link->getShapes().size()!=1 || link->getShapes()[0]->type!=shapes::CYLINDER)
    throw std::runtime_error("Strike exit requires the unchanged single-cylinder drumstick model");
  auto cylinder=static_cast<const shapes::Cylinder*>(link->getShapes()[0].get());
  double padding=c.world_padding["robot_padding_m"].asDouble();
  // A capsule with this extended axis encloses the padded cylinder, including
  // its flat-end corners. It is deliberately not an inscribed approximation.
  double radius=cylinder->radius+padding,half=cylinder->length/2.+padding;
  auto axis=[&](const Q& q) {
    c.state.setJointGroupPositions(c.group,q);c.state.update();
    Eigen::Isometry3d t=c.state.getCollisionBodyTransform(link,0);
    return std::make_pair((t*Eigen::Vector3d(0,0,-half)).eval(),(t*Eigen::Vector3d(0,0,half)).eval());
  };
  std::vector<ExitCell> cells;
  auto acm=c.scene.getAllowedCollisionMatrix();
  auto ids=c.scene.getWorld()->getObjectIds();
  for(const auto& id:ids) {
    auto object=c.scene.getWorld()->getObject(id);
    for(size_t i=0;i<object->shapes_.size();i++) {
      const auto& shape=object->shapes_[i];const auto& pose=object->shape_poses_[i];
      if(!pose.linear().isApprox(Eigen::Matrix3d::Identity(),1e-12))
        throw std::runtime_error("Strike exit cell proof requires axis-aligned world geometry");
      if(shape->type==shapes::OCTREE) {
        auto tree=static_cast<const shapes::OcTree*>(shape.get())->octree;
        for(auto it=tree->begin_leafs();it!=tree->end_leafs();++it) if(tree->isNodeOccupied(*it)) {
          Eigen::Vector3d center=pose*Eigen::Vector3d(it.getX(),it.getY(),it.getZ());
          Eigen::Vector3d extent=Eigen::Vector3d::Constant(it.getSize()/2.);
          cells.push_back({center-extent,center+extent,0.,0.});
        }
      } else if(shape->type==shapes::BOX) {
        auto box=static_cast<const shapes::Box*>(shape.get());
        Eigen::Vector3d extent(box->size[0]/2.,box->size[1]/2.,box->size[2]/2.);
        cells.push_back({pose.translation()-extent,pose.translation()+extent,0.,0.});
      } else throw std::runtime_error("Unsupported world shape in strike exit; no exemptions granted");
    }
    // ONLY this stick/world pair is delegated to the contact-exit proof.
    // Self/other-arm collisions, all other links and all world cells remain.
    acm.setEntry(c.stick_link,id,true);
  }
  if(cells.empty())throw std::runtime_error("Strike exit refuses an empty obstacle scene");
  // Broad-phase only: bound all sampled axis poses plus a full padded capsule.
  // Exact collision/penetration below uses the SAME padded cylinder as MoveIt.
  Eigen::Vector3d sweep_low=Eigen::Vector3d::Constant(INFINITY),sweep_high=-sweep_low;
  for(const auto& value:values) {
    auto ab=axis(vector7(value));
    sweep_low=sweep_low.cwiseMin(ab.first).cwiseMin(ab.second);
    sweep_high=sweep_high.cwiseMax(ab.first).cwiseMax(ab.second);
  }
  sweep_low.array()-=radius+.005;sweep_high.array()+=radius+.005;
  size_t total_cells=cells.size();
  cells.erase(std::remove_if(cells.begin(),cells.end(),[&](const ExitCell& cell) {
    return (cell.high.array()<sweep_low.array()).any() || (cell.low.array()>sweep_high.array()).any();
  }),cells.end());
  auto stick_shape=std::make_shared<fcl::Cylinderd>(radius,2.*half);
  fcl::CollisionObjectd stick(stick_shape);
  auto penetration=[&](const ExitCell& cell) {
    auto size=(cell.high-cell.low).eval();
    fcl::CollisionObjectd box(std::make_shared<fcl::Boxd>(size.x(),size.y(),size.z()));
    Eigen::Isometry3d pose=Eigen::Isometry3d::Identity();pose.translation()=(cell.low+cell.high)/2.;
    box.setTransform(pose);box.computeAABB();
    fcl::CollisionRequestd request(16,true);fcl::CollisionResultd result;
    fcl::collide(&stick,&box,request,result);
    if(!result.isCollision())return -1.;
    double depth=0.;for(size_t k=0;k<result.numContacts();k++)depth=std::max(depth,result.getContact(k).penetration_depth);
    return depth;
  };
  axis(start);size_t overlaps=0;
  stick.setTransform(c.state.getCollisionBodyTransform(link,0));stick.computeAABB();
  for(auto& cell:cells) {
    cell.initial=cell.previous=penetration(cell);
    if(cell.initial>=0.)overlaps++;
  }
  // Voxel cells are not separate physical objects. A lifting stick can leave
  // one cell and enter a touching cell of the SAME surface as its margin rolls
  // across cell corners. Keep separate contact components, without bridging
  // gaps; allow only components already touched at Hold. Require BOTH maximum
  // and summed penetration to decrease over the whole checked withdrawal.
  std::vector<size_t> components(cells.size());
  for(size_t i=0;i<cells.size();i++)components[i]=i;
  auto root=[&](size_t x){while(components[x]!=x)x=components[x];return x;};
  for(size_t i=0;i<cells.size();i++)for(size_t j=0;j<i;j++) {
    if((cells[i].low.array()<=cells[j].high.array()+1e-10).all() &&
       (cells[j].low.array()<=cells[i].high.array()+1e-10).all())components[root(i)]=root(j);
  }
  std::set<size_t> allowed_components;
  for(size_t i=0;i<cells.size();i++)if(cells[i].initial>=0.)allowed_components.insert(root(i));
  Json::Value out;out["status"]="checked_strike_exit";out["all_valid"]=false;
  out["policy"]="monotone_single_joint_contact_exit_v1";
  out["initial_contact_components"]=Json::UInt64(allowed_components.size());
  out["initial_overlap_cells"]=Json::UInt64(overlaps);out["occupied_cells_checked"]=Json::UInt64(total_cells);out["broadphase_candidates"]=Json::UInt64(cells.size());
  out["capsule_radius_m"]=radius;out["capsule_axis_half_length_m"]=half;
  out["world_cells_removed"]=0;out["padding_unchanged"]=true;
  out["self_and_other_links_checked"]=true;out["edge_l1_step_rad"]=EDGE_L1;
  Q previous=start;size_t checked=0;
  std::map<size_t,std::pair<double,double>> previous_depths;
  auto check=[&](const Q& q) {
    auto ab=axis(q);
    stick.setTransform(c.state.getCollisionBodyTransform(link,0));stick.computeAABB();
    double max_depth=0.,sum_depth=0.;
    std::map<size_t,std::pair<double,double>> depths;
    for(auto component:allowed_components)depths[component]={0.,0.};
    for(size_t i=0;i<cells.size();i++) {
      auto& cell=cells[i];double distance=segmentBoxDistance(ab.first,ab.second,cell.low,cell.high);
      double depth=distance>radius?-1.:penetration(cell);
      if(depth>=0. && !allowed_components.count(root(i))) {
        out["reason"]="new_contact_component";
        out["cell_index"]=Json::UInt64(i);out["penetration_m"]=depth;out["previous_penetration_m"]=cell.previous;
        out["sample"]=jsonQ(q);return false;
      }
      cell.previous=depth;
      max_depth=std::max(max_depth,depth);sum_depth+=std::max(0.,depth);
      if(depth>=0.) {auto& d=depths[root(i)];d.first=std::max(d.first,depth);d.second+=depth;}
    }
    for(const auto& item:depths) {
      auto previous=previous_depths.find(item.first);
      if(previous!=previous_depths.end() &&
         (item.second.first>previous->second.first+1e-8 || item.second.second>previous->second.second+1e-8)) {
        out["reason"]="increasing_contact_envelope";out["component"]=Json::UInt64(item.first);
        out["max_penetration_m"]=item.second.first;out["previous_max_penetration_m"]=previous->second.first;
        out["sum_penetration_m"]=item.second.second;out["previous_sum_penetration_m"]=previous->second.second;
        out["sample"]=jsonQ(q);return false;
      }
    }
    if(checked==0) {out["initial_max_penetration_m"]=max_depth;out["initial_sum_penetration_m"]=sum_depth;}
    previous_depths=depths;
    if(!c.valid(q,true,&acm)) {out["reason"]="non_permitted_collision_or_limit";out["details"]=c.last;return false;}
    checked++;return true;
  };
  if(!check(start))return out;
  for(Json::ArrayIndex i=1;i<values.size();i++) {
    Q next=vector7(values[i]);
    for(size_t j=0;j<7;j++) if(int(j)!=joint && std::abs(next[j]-start[j])>1e-12)
      throw std::runtime_error("Strike exit cannot move non-strike joints");
    if(sign*(next[joint]-previous[joint])<-1e-12 || sign*(goal[joint]-next[joint])<-1e-12)
      throw std::runtime_error("Strike exit is not monotone to prime");
    size_t n=std::max(size_t(1),size_t(std::ceil(std::abs(next[joint]-previous[joint])/EDGE_L1)));
    for(size_t k=1;k<=n;k++) {
      Q q=previous;q[joint]+=(next[joint]-previous[joint])*double(k)/n;
      if(!check(q))return out;
    }
    previous=next;
  }
  for(const auto& cell:cells) if(cell.previous>=0.) {out["reason"]="prime_stick_not_clear";return out;}
  if(!c.valid(goal,true)) {out["reason"]="prime_not_collision_free";out["details"]=c.last;return out;}
  out["final_max_penetration_m"]=0.;out["final_sum_penetration_m"]=0.;
  out["envelope_checked_per_component"]=true;out["numerical_penetration_tolerance_m"]=1e-8;
  out["all_valid"]=true;out["samples_and_edges"]=Json::UInt64(checked);out["prime_fully_checked"]=true;
  return out;
}
