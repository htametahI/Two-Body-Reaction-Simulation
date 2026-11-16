#include "tig.hh"
#include "analysis.hh"
#include "construction.hh"
#include "event.hh"
#include "mode.hh"
#include "reconstruction.hh"
#include "G4AnalysisManager.hh"
#include "G4Event.hh"
#include "G4ParticleDefinition.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4StepPoint.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include <algorithm>
#include <stdexcept>

Tig::Tig(const G4String &name, 
  const std::vector<G4LogicalVolume*> &crystals,
  const std::vector<G4ThreeVector> &centers)
  : G4VSensitiveDetector(name), fCrystalHits(crystals.size()) {

  for(std::size_t i = 0; i < crystals.size(); i++){
    if(crystals[i]){ 
      fIndexOf[crystals[i]] = static_cast<G4int>(i);
    }
  }    
  
  fCenters = centers;
}

void Tig::Initialize(G4HCofThisEvent *) {
  for (auto &hit : fCrystalHits) hit = CrystalHit{};
}

G4bool Tig::ProcessHits(G4Step *step, G4TouchableHistory *) {
  const auto edep = step->GetTotalEnergyDeposit();
  if (edep <= 0.0) return false;

  const auto *pre = step->GetPreStepPoint();
  const auto *post = step->GetPostStepPoint();
  const auto *lv = pre->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
  const auto it = fIndexOf.find(lv);
  if(it == fIndexOf.end()) return false;

  fCrystalHits[it->second].edep += edep;
  //fCrystalHits[it->second].theta = step->GetPreStepPoint()->GetMomentumDirection().theta();
  //fCrystalHits[it->second].phi = step->GetPreStepPoint()->GetMomentumDirection().phi();
  fCrystalHits[it->second].sumPos += edep * 0.5 * (pre->GetPosition() + post->GetPosition()); // used to calculate energy-weighted position

  const G4double t = 0.5 * (pre->GetGlobalTime() + step->GetPostStepPoint()->GetGlobalTime());
  fCrystalHits[it->second].tFirst = std::min(fCrystalHits[it->second].tFirst, t); // min is order independent (Geant4 doesnt track chronologically)

  return true;
}

void Tig::EndOfEvent(G4HCofThisEvent *) {
  if ((gSimulationMode != SimulationMode::Reaction) && 
      (gSimulationMode != SimulationMode::Source)) return;
  auto *manager = G4RunManager::GetRunManager();
  const auto *event = manager->GetCurrentEvent();
  auto *eventAction = const_cast<EventAction *>(
      dynamic_cast<const EventAction *>(manager->GetUserEventAction()));
  if (!event || !eventAction) throw std::logic_error("Tig requires an event and EventAction");

  const auto nHit = static_cast<G4int>(std::count_if(
      fCrystalHits.begin(), fCrystalHits.end(), [](const CrystalHit &h) { return h.edep > 0.0; }));

  // Store multiplicity: zero and multiple hits must remain
  // distinguishable in event outputs and run totals. 
  eventAction->StoreTigMultiplicity(nHit);

  if(nHit == 0) return;

  const auto *detector = dynamic_cast<const DetectorConstruction *>(manager->GetUserDetectorConstruction());
  if (!detector) throw std::logic_error("Tig requires DetectorConstruction");

  const G4int tigStart = detector->GetTigStart(); // Get the offset in det start given in DetectionConstruction::Construct()

  auto *man = G4AnalysisManager::Instance();
  const auto &t = Analysis::Get().tig;

  for(std::size_t i = 0; i < fCrystalHits.size(); i++){
    const auto &hit = fCrystalHits[i];
    if(hit.edep <= 0.0) continue;

    auto wrap = [](G4double ph) { return ph < 0 ? ph + 360.0*deg : ph; }; // lambda to set phi [0,360] (G4 uses -180 -> 180) , adjust to match data definition
    const G4ThreeVector &c = fCenters[i]; // crystal centers from their bounding box
    const G4ThreeVector p = hit.sumPos / hit.edep; // energy-weighted hit center 

    man->FillNtupleIColumn(t.id, t.eventID, event->GetEventID());
    // Vector index i = (detNum-1)*4 + cryNum
    man->FillNtupleIColumn(t.id, t.detNum, static_cast<G4int>(i / 4) + tigStart); // clover 1..N
    man->FillNtupleIColumn(t.id, t.cryNum, static_cast<G4int>(i % 4)); // crystal 0..3
    man->FillNtupleDColumn(t.id, t.depositedEnergy, hit.edep / MeV);
    man->FillNtupleDColumn(t.id, t.time, hit.tFirst / ns);
    man->FillNtupleDColumn(t.id, t.theta, c.theta() / deg);
    man->FillNtupleDColumn(t.id, t.phi, wrap(c.phi()) / deg);
    man->FillNtupleDColumn(t.id, t.thetaHit, p.theta() / deg);
    man->FillNtupleDColumn(t.id, t.phiHit, wrap(p.phi()) / deg);
    man->AddNtupleRow(t.id);
  }

}
